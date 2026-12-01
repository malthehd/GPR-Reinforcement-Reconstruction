# -*- coding: utf-8 -*-
"""Abaqus/CAE Python importer for the companion Grasshopper schema_version=3 JSON.

Run inside ABAQUS/CAE: File > Run Script.
Choose the JSON file interactively on every run (Cancel aborts the import).

Creates:
- One rectangular 3D concrete solid, global longitudinal direction = X
- T3D2 truss elements for both reinforcement families, embedded into C3D8 host
- EXACT seed counts on rectangular concrete edges and on rebar wires
- Reference points at bottom/top end-face centers
- Whole-face kinematic couplings, all 6 DOFs selected
- Initial-step displacement BCs controlled by Grasshopper 6x True/False values
- Static-1 step; NO imposed loads or job submission
- A CAE database saved in the JSON directory

All inputs in JSON are already converted to SI (m, N, Pa).
The Rhino input section MUST be a straight-axis, Y/Z-aligned rectangle.
Each longitudinal bar is a straight X-directed centerline (2 endpoints),
and each stirrup is a closed 4-sided rectangle (4 corners).
"""

import json
import math
import os
import sys
import base64
import subprocess

from abaqus import mdb, getInput
from abaqusConstants import (THREE_D, DEFORMABLE_BODY, ON, OFF,
                            IMPRINT, STANDARD, STRUCTURED, HEX,
                            C3D8, T3D2, FIXED, WHOLE_SURFACE,
                            KINEMATIC, UNSET, UNIFORM, CARTESIAN, ABSOLUTE, UNION)
import regionToolset
import mesh

# Initial directory only: no JSON file is ever selected automatically.
JSON_START_DIR = r"C:\Users\malth\OneDrive - Danmarks Tekniske Universitet\Autumn 2026 Project Family - General\BEng_Malthe&Christian&Carlo\Calculations\Final abaqus modelling\Abaqus_model\jsonfiles"
MODEL_NAME = 'RC_Column'
CAE_NAME = 'RC_Column_Embedded.cae'
GEOM_TOL = 1.0e-6


def choose_json_file():
    start_dir = JSON_START_DIR
    if not os.path.isdir(start_dir):
        start_dir = os.getcwd()
    if os.name == 'nt':
        # Use a separate Windows file dialog, without depending on Tkinter.
        # Base64 preserves non-ASCII characters in Windows paths.
        ps = r"""
Add-Type -AssemblyName System.Windows.Forms
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Title = 'Select Grasshopper model JSON'
$d.Filter = 'JSON files (*.json)|*.json'
$d.InitialDirectory = $env:RC_JSON_START_DIR
$d.CheckFileExists = $true
$d.Multiselect = $false
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
try {
    if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($d.FileName)))
    } else {
        [Console]::WriteLine('CANCEL')
    }
} finally {
    $d.Dispose()
    $owner.Dispose()
}
"""
        try:
            env = os.environ.copy()
            env['RC_JSON_START_DIR'] = start_dir
            proc = subprocess.Popen(
                ['powershell.exe', '-NoProfile', '-STA', '-Command', ps],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            out, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(str(err))
            result = out.strip()
            if result == b'CANCEL':
                return None
            if not result:
                raise RuntimeError('File dialog returned no result')
            selected = base64.b64decode(result).decode('utf-8')
            if not os.path.isfile(selected):
                raise RuntimeError('Selected file not found')
            return selected
        except Exception as exc:
            print('Windows file dialog unavailable; using Abaqus input dialog: %s' % exc)
    # Native Abaqus fallback: paste the full path or cancel.
    value = getInput('Enter full path to the Grasshopper JSON file:')
    if value is None or not value.strip():
        return None
    return value.strip().strip('"')


def read_configuration():
    path = choose_json_file()
    if path is None:
        return None, None
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise IOError('Selected JSON file not found: %s' % path)
    if os.path.splitext(path)[1].lower() != '.json':
        raise ValueError('Please select a .json file')
    with open(path, 'r') as f:
        cfg = json.load(f)
    if cfg.get('schema_version') != 3:
        raise ValueError('Requires schema_version=3 Grasshopper exporter')
    if cfg.get('units',{}).get('length') != 'm':
        raise ValueError('Expected length unit m in JSON')
    if cfg['geometry'].get('column_axis') != 'X':
        raise ValueError('Only global +X columns supported')
    return cfg, path


def validated_geometry(cfg):
    g = cfg['geometry']
    L = float(g['column_length'])
    yz = g['concrete_boundary_yz']
    if len(yz) != 4:
        raise ValueError('Concrete boundary must contain exactly 4 rectangle corners')
    ymin = min(p[0] for p in yz)
    ymax = max(p[0] for p in yz)
    zmin = min(p[1] for p in yz)
    zmax = max(p[1] for p in yz)
    for y,z in [(ymin,zmin),(ymin,zmax),(ymax,zmin),(ymax,zmax)]:
        if not any(abs(p[0]-y)<1e-5 and abs(p[1]-z)<1e-5 for p in yz):
            raise ValueError('Concrete section is not a global YZ-aligned rectangle')
    if min(ymax-ymin,zmax-zmin,L) <= 0:
        raise ValueError('Invalid concrete section or column length')
    m = cfg['mesh']
    for field in ('concrete_x','concrete_y','concrete_z','longitudinal_x','stirrup_per_side'):
        value = m[field]
        if isinstance(value,bool) or int(value)!=value or value<1:
            raise ValueError('Invalid mesh count: '+field)
    supports = cfg['supports']
    for key, x in [('bottom',0.0),('top',L)]:
        p = supports[key]['point_xyz']
        if (len(p)!=3 or abs(p[0]-x)>GEOM_TOL or
            abs(p[1]-(ymin+ymax)/2.)>GEOM_TOL or
            abs(p[2]-(zmin+zmax)/2.)>GEOM_TOL):
            raise ValueError('Reference point '+key+' must be at section center of end face')
        vals = supports[key]['fixed']
        if len(vals)!=6 or not all(type(v)==bool for v in vals):
            raise ValueError(key+' BC must provide six JSON booleans')
    if supports.get('coupling_type') != 'KINEMATIC' or supports.get('couple_all_dofs') is not True:
        raise ValueError('Importer requires 6-DOF kinematic couplings')
    return L, (ymin,ymax,zmin,zmax)


def make_materials(model, cfg):
    c = cfg['materials']['concrete']
    s = cfg['materials']['steel']
    material = model.Material(name='Concrete')
    material.Elastic(table=((float(c['E']),float(c['nu'])),))
    material = model.Material(name='Steel')
    material.Elastic(table=((float(s['E']),float(s['nu'])),))
    model.HomogeneousSolidSection(name='ConcreteSection',material='Concrete',thickness=None)
    r1 = float(cfg['sections']['longitudinal_diameter'])
    r2 = float(cfg['sections']['stirrup_diameter'])
    model.TrussSection(name='LongitudinalSection',material='Steel',area=math.pi*r1*r1/4.)
    model.TrussSection(name='StirrupSection',material='Steel',area=math.pi*r2*r2/4.)


def make_concrete(model, L, dims, mesh_cfg):
    ymin,ymax,zmin,zmax = dims
    # Part local coordinates: x_local = Y_global, y_local = Z_global,
    # z_local = X_global. The assembly is rotated by +120 deg about (1,1,1)
    # to map (x_local, y_local, z_local) -> (Y_global, Z_global, X_global).
    sketch = model.ConstrainedSketch(name='ConcreteSectionSketch',sheetSize=max(10.0,4.*L))
    sketch.rectangle(point1=(ymin,zmin),point2=(ymax,zmax))
    p = model.Part(name='Concrete', dimensionality=THREE_D,type=DEFORMABLE_BODY)
    p.BaseSolidExtrude(sketch=sketch,depth=L)
    p.SectionAssignment(region=regionToolset.Region(cells=p.cells[:]),
                        sectionName='ConcreteSection')
    if len(p.cells)!=1:
        raise RuntimeError('Concrete is not one continuous solid')

    groups = {'y':[], 'z':[], 'x':[]}
    for edge in p.edges:
        v = edge.getVertices()
        if len(v)!=2:
            raise RuntimeError('Concrete contains non-straight geometry edge')
        a = p.vertices[v[0]].pointOn[0]
        b = p.vertices[v[1]].pointOn[0]
        d = [abs(a[k]-b[k]) for k in range(3)]
        if len([x for x in d if x > GEOM_TOL]) != 1:
            raise RuntimeError('Expected axis-aligned concrete edges')
        # Local x=global Y; local y=global Z; local z=global X.
        local_axis = d.index(max(d))
        groups[('y','z','x')[local_axis]].append(edge)
    if any(len(groups[axis])!=4 for axis in ('x','y','z')):
        raise RuntimeError('Concrete should have 4 edges parallel to each axis')

    p.seedEdgeByNumber(edges=tuple(groups['x']),number=int(mesh_cfg['concrete_x']),constraint=FIXED)
    p.seedEdgeByNumber(edges=tuple(groups['y']),number=int(mesh_cfg['concrete_y']),constraint=FIXED)
    p.seedEdgeByNumber(edges=tuple(groups['z']),number=int(mesh_cfg['concrete_z']),constraint=FIXED)
    p.setMeshControls(regions=p.cells[:],elemShape=HEX,technique=STRUCTURED)
    p.setElementType(regions=(p.cells[:],),
                     elemTypes=(mesh.ElemType(elemCode=C3D8,elemLibrary=STANDARD),))
    p.generateMesh()
    expected = int(mesh_cfg['concrete_x']*mesh_cfg['concrete_y']*mesh_cfg['concrete_z'])
    if len(p.elements)!=expected:
        raise RuntimeError('Concrete mesh produced %s elements; expected %s' %
                           (len(p.elements),expected))
    return p


def segments_for_curves(curves, closed, kind):
    segments = []
    expected_edges = 0
    for i, curve in enumerate(curves):
        if closed:
            if len(curve)!=4:
                raise ValueError('%s %s is not a four-sided stirrup' % (kind,i+1))
            if any(abs(p[0]-curve[0][0])>GEOM_TOL for p in curve):
                raise ValueError('Stirrup %s is not at a constant global X' % (i+1))
            indices = [(0,1),(1,2),(2,3),(3,0)]
        else:
            if len(curve)!=2:
                raise ValueError('Longitudinal bar %s must have 2 endpoints' % (i+1))
            if (abs(curve[0][1]-curve[1][1])>GEOM_TOL or
                abs(curve[0][2]-curve[1][2])>GEOM_TOL):
                raise ValueError('Longitudinal bar %s must be parallel to X' % (i+1))
            indices = [(0,1)]
        for a,b in indices:
            segments.append((tuple(float(v) for v in curve[a]),
                             tuple(float(v) for v in curve[b])))
            expected_edges+=1
    return tuple(segments),expected_edges


def make_rebar(model, curves, name, section, closed, seeds):
    segments, expected_edges = segments_for_curves(curves,closed,name)
    if expected_edges==0:
        return None
    p = model.Part(name=name,dimensionality=THREE_D,type=DEFORMABLE_BODY)
    p.WirePolyLine(points=segments,mergeType=IMPRINT,meshable=ON)
    if len(p.edges)!=expected_edges:
        raise RuntimeError('%s has %s edges, expected %s. '
                           'Check duplicate/repeated/overlapping centerlines.' %
                           (name,len(p.edges),expected_edges))
    p.SectionAssignment(region=regionToolset.Region(edges=p.edges[:]),sectionName=section)
    p.seedEdgeByNumber(edges=p.edges[:],number=int(seeds),constraint=FIXED)
    p.setElementType(regions=(p.edges[:],),
                     elemTypes=(mesh.ElemType(elemCode=T3D2,elemLibrary=STANDARD),))
    p.generateMesh()
    n_expected=expected_edges*int(seeds)
    if len(p.elements)!=n_expected:
        raise RuntimeError('%s has %s FE elements; expected %s' %
                           (name,len(p.elements),n_expected))
    return p


def create_end_surface(assembly, inst, x, name):
    # Verify all face vertices are on the end plane, then pass a native
    # FaceArray slice rather than a tuple of individual Face objects.
    indices=[]
    for face in inst.faces:
        vertices=face.getVertices()
        if vertices and all(abs(inst.vertices[i].pointOn[0][0]-x) <= GEOM_TOL
                            for i in vertices):
            indices.append(face.index)
    if len(indices)!=1:
        raise RuntimeError('%s should contain one end face at X=%g; found %s' %
                           (name,x,len(indices)))
    i=indices[0]
    return assembly.Surface(name=name,side1Faces=inst.faces[i:i+1])


def create_reference_and_coupling(model,assembly,surface,xyz,suffix):
    rpfeature = assembly.ReferencePoint(point=tuple(xyz))
    rp = assembly.referencePoints[rpfeature.id]
    rp_set = assembly.Set(name='RP_'+suffix,referencePoints=(rp,))
    model.Coupling(name='COUPLING_'+suffix,
                   controlPoint=rp_set,surface=surface,
                   influenceRadius=WHOLE_SURFACE,
                   couplingType=KINEMATIC,
                   localCsys=None,
                   u1=ON,u2=ON,u3=ON,ur1=ON,ur2=ON,ur3=ON)
    return rp_set


def make_bc(model,region,fixed,suffix):
    if not any(fixed):
        print('All DOFs free at RP_'+suffix+'; no BC created there.')
        return
    dofs=[0.0 if v else UNSET for v in fixed]
    model.DisplacementBC(name='BC_'+suffix,createStepName='Initial',
                         region=region,
                         u1=dofs[0],u2=dofs[1],u3=dofs[2],
                         ur1=dofs[3],ur2=dofs[4],ur3=dofs[5],
                         amplitude=UNSET,distributionType=UNIFORM)


def build():
    cfg,path=read_configuration()
    if cfg is None:
        print('Import cancelled. No model changed.')
        return
    L,dims=validated_geometry(cfg)
    mesh_cfg=cfg['mesh']
    if MODEL_NAME in mdb.models:
        del mdb.models[MODEL_NAME]
    model=mdb.Model(name=MODEL_NAME)
    make_materials(model,cfg)
    pcon=make_concrete(model,L,dims,mesh_cfg)
    plong=make_rebar(model,cfg['geometry']['longitudinal_curves'],
                    'Longitudinal','LongitudinalSection',False,
                    mesh_cfg['longitudinal_x'])
    pstir=make_rebar(model,cfg['geometry']['stirrup_curves'],
                    'Stirrups','StirrupSection',True,
                    mesh_cfg['stirrup_per_side'])

    a=model.rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    a.Instance(name='Concrete-1',part=pcon,dependent=ON)
    a.rotate(instanceList=('Concrete-1',),axisPoint=(0.0,0.0,0.0),
             axisDirection=(1.0,1.0,1.0),angle=120.0)
    if plong is not None:
        a.Instance(name='Longitudinal-1',part=plong,dependent=ON)
    if pstir is not None:
        a.Instance(name='Stirrups-1',part=pstir,dependent=ON)
    a.regenerate()
    ci=a.instances['Concrete-1']

    # Verify instance rotation: bounding box must be [0,L] in global X.
    bbox=ci.vertices.getBoundingBox()
    low,high=bbox['low'],bbox['high']
    ymin,ymax,zmin,zmax=dims
    targets=((0.0,L),(ymin,ymax),(zmin,zmax))
    for i,(low_expected,high_expected) in enumerate(targets):
        if abs(low[i]-low_expected)>GEOM_TOL or abs(high[i]-high_expected)>GEOM_TOL:
            raise RuntimeError('Concrete instance is not oriented along global +X; bbox='+str(bbox))

    host=a.Set(name='CONCRETE_HOST',cells=ci.cells[:])
    # Use native EdgeArray objects per instance, not a mixed tuple of Edges.
    # Assembly-level Boolean union keeps the instance ownership of each edge.
    rebar_instances=[]
    if plong is not None:
        rebar_instances.append(('LONGITUDINAL_EMBEDDED','Longitudinal-1'))
    if pstir is not None:
        rebar_instances.append(('STIRRUPS_EMBEDDED','Stirrups-1'))
    if not rebar_instances:
        raise RuntimeError('No rebar geometry imported')
    rebar_sets=[]
    for set_name, instance_name in rebar_instances:
        edges=a.instances[instance_name].edges[:]
        if len(edges)==0:
            raise RuntimeError('No edges in '+instance_name)
        rebar_sets.append(a.Set(name=set_name,edges=edges))
    if len(rebar_sets)==1:
        embedded=a.Set(name='ALL_REBAR_EMBEDDED',
                       edges=a.instances[rebar_instances[0][1]].edges[:])
    else:
        embedded=a.SetByBoolean(name='ALL_REBAR_EMBEDDED',
                                sets=tuple(rebar_sets),operation=UNION)
    model.EmbeddedRegion(name='EMBEDDED_REBAR_IN_CONCRETE',
                         embeddedRegion=embedded,hostRegion=host,
                         toleranceMethod=ABSOLUTE,
                         absoluteTolerance=1.0e-6)

    bottom_surf=create_end_surface(a,ci,0.0,'BOTTOM_SURFACE')
    top_surf=create_end_surface(a,ci,L,'TOP_SURFACE')
    sb=cfg['supports']['bottom']
    st=cfg['supports']['top']
    rpb=create_reference_and_coupling(model,a,bottom_surf,sb['point_xyz'],'BOTTOM')
    rpt=create_reference_and_coupling(model,a,top_surf,st['point_xyz'],'TOP')
    make_bc(model,rpb,sb['fixed'],'BOTTOM')
    make_bc(model,rpt,st['fixed'],'TOP')
    model.StaticStep(name='Static-1',previous='Initial')
    a.regenerate()

    cae_path=os.path.join(os.path.dirname(path),CAE_NAME)
    mdb.saveAs(pathName=cae_path)
    print('\nSUCCESS - Saved: '+cae_path)
    print('Concrete C3D8: %d elements (X:%d Y:%d Z:%d)' %
          (len(pcon.elements),mesh_cfg['concrete_x'],mesh_cfg['concrete_y'],mesh_cfg['concrete_z']))
    if plong is not None:
        print('Longitudinal T3D2: %d elements, %d per bar' %
              (len(plong.elements),mesh_cfg['longitudinal_x']))
    if pstir is not None:
        print('Stirrups T3D2: %d elements, %d per side, %d per stirrup' %
              (len(pstir.elements),mesh_cfg['stirrup_per_side'],4*mesh_cfg['stirrup_per_side']))
    print('Embedded region: ALL_REBAR_EMBEDDED -> CONCRETE_HOST')
    print('Kinematic couplings (all 6 DOFs): BOTTOM_SURFACE / TOP_SURFACE')
    print('RP positions: %s and %s' % (sb['point_xyz'],st['point_xyz']))
    print('BC bottom: %s | BC top: %s' % (sb['fixed'],st['fixed']))
    print('No loads or job submitted. Static-1 step is ready for loading.')


if __name__ == '__main__':
    build()
