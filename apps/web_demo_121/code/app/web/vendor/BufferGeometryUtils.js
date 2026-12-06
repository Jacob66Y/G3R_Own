import { BufferGeometry } from 'three';

// Triverse and Trellis meshes are already triangles. This exists so GLTFLoader can import.
export function toTrianglesDrawMode(geometry) {
  if (geometry instanceof BufferGeometry) {
    throw new Error('Triangle strips and fans are not used by these models.');
  }
  return geometry;
}
