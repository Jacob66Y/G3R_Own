"""Stream compatible native triangle PLYs without constructing a triangle soup."""
from pathlib import Path

import numpy as np
from plyfile import PlyData


def merge_plys(paths, output):
    parts=[]
    for path in paths:
        data=PlyData.read(path,mmap='r',known_list_len={'face':{'vertex_indices':3}})
        if data.text or data.byte_order != '<' or set(e.name for e in data.elements)!={'vertex','face'}:
            raise ValueError(f'Expected binary little-endian vertex/triangle PLY: {path}')
        if not len(data['face'].data):
            continue
        if list(data['face'].properties)[0].name!='vertex_indices' or len(data['face'].properties)!=1:
            raise ValueError('Unsupported per-face properties')
        if data['face'].data['vertex_indices'].shape[1:]!=(3,):
            raise ValueError('Non-triangular PLY')
        if data['face'].data.dtype.itemsize != 1+3*data['face'].data['vertex_indices'].dtype.itemsize:
            raise ValueError('Expected one-byte triangle list counts')
        if parts and data['face'].data.dtype != parts[0]['face'].data.dtype:
            raise ValueError('Incompatible face schemas')
        parts.append(data)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if not parts:
        # Match the pipeline's valid empty plain-mesh representation.
        import trimesh
        trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False).export(output)
        return dict(path=str(output),vertices=0,faces=0,empty=True)
    vertices=sum(len(p['vertex'].data) for p in parts)
    faces=sum(len(p['face'].data) for p in parts)
    index_dtype=parts[0]['face'].data['vertex_indices'].dtype
    if vertices-1>np.iinfo(index_dtype).max:
        raise ValueError('Combined PLY exceeds face index range')
    fields={};properties={}
    for part in parts:
        for prop in part['vertex'].properties:
            dtype=part['vertex'].data.dtype.fields[prop.name][0]
            if prop.name in fields and fields[prop.name]!=dtype:raise ValueError('Incompatible vertex property types')
            fields[prop.name]=dtype;properties[prop.name]=str(prop)
    colors=['red','green','blue','alpha']
    for part in parts:
        missing=set(fields)-set(part['vertex'].data.dtype.names)
        if missing-set(colors):raise ValueError('Cannot invent missing vertex attributes: '+str(missing))
    vertex_dtype=np.dtype(list(fields.items()))
    # Trimesh's legacy concatenation gives uncolored geometry this default.
    # Keep explicit colors and all other properties exactly as serialized.
    from trimesh.visual.color import DEFAULT_COLOR
    defaults=dict(zip(colors,DEFAULT_COLOR))
    header=['ply','format binary_little_endian 1.0',f'element vertex {vertices}']
    header.extend(properties.values())
    header.extend([f'element face {faces}',str(parts[0]['face'].properties[0]),'end_header'])
    temporary=output.with_suffix(output.suffix+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(('\n'.join(header)+'\n').encode('ascii'))
        for part in parts:
            data=part['vertex'].data
            for i in range(0,len(data),1_000_000):
                block=data[i:i+1_000_000]
                if block.dtype!=vertex_dtype:
                    converted=np.empty(len(block),vertex_dtype)
                    for name in fields:
                        converted[name]=block[name] if name in block.dtype.names else defaults[name]
                    block=converted
                stream.write(block.tobytes())
        offset=0
        for part in parts:
            data=part['face'].data
            for i in range(0,len(data),1_000_000):
                values=data[i:i+1_000_000]['vertex_indices']
                # plyfile exposes the list-count byte as unnamed padding;
                # numpy structured copies do not preserve padding bytes.
                block=np.empty(len(values),dtype=[('count','u1'),('vertex_indices',index_dtype,(3,))])
                block['count']=3
                block['vertex_indices']=values+offset
                stream.write(block.tobytes())
            offset+=len(part['vertex'].data)
    temporary.replace(output)
    return dict(path=str(output),vertices=vertices,faces=faces,bytes=output.stat().st_size,
                all_vertex_properties_preserved=True)
