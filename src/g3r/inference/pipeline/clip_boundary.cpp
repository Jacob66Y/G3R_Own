// Ordered Sutherland-Hodgman clipping of packed XYZ/RGBA triangles.
// Compile without fast-math or FMA contraction to retain the Python arithmetic.
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" int64_t clip_boundary(const double* input, int64_t triangles,
                                  double* output, int64_t capacity) {
    int64_t emitted = 0;
    for (int64_t i = 0; i < triangles; ++i) {
        double a[16][7], b[16][7];
        std::memcpy(a, input + i*21, 21*sizeof(double));
        int count = 3;
        for (int axis = 0; axis < 3 && count; ++axis) {
            for (int side = 0; side < 2 && count; ++side) {
                const double bound = side ? .5 : -.5;
                const double sign = side ? -1. : 1.;
                int next = 0;
                int previous = count - 1;
                bool was_inside = sign*(a[previous][axis] - bound) >= 0;
                for (int current = 0; current < count; ++current) {
                    bool inside = sign*(a[current][axis] - bound) >= 0;
                    if (inside != was_inside) {
                        if (next >= 16) return -1;
                        double t = (bound-a[previous][axis])/(a[current][axis]-a[previous][axis]);
                        for (int c = 0; c < 7; ++c)
                            b[next][c] = a[previous][c] + t*(a[current][c]-a[previous][c]);
                        b[next][axis] = bound;
                        ++next;
                    }
                    if (inside) {
                        if (next >= 16) return -1;
                        std::memcpy(b[next++], a[current], 7*sizeof(double));
                    }
                    previous = current;
                    was_inside = inside;
                }
                count = next;
                std::memcpy(a, b, count*7*sizeof(double));
            }
        }
        for (int j = 1; j < count-1; ++j) {
            double u[3], v[3], cross[3];
            for (int c = 0; c < 3; ++c) {
                u[c] = a[j][c] - a[0][c];
                v[c] = a[j+1][c] - a[0][c];
            }
            cross[0] = u[1]*v[2]-u[2]*v[1];
            cross[1] = u[2]*v[0]-u[0]*v[2];
            cross[2] = u[0]*v[1]-u[1]*v[0];
            double area = .5*std::sqrt(cross[0]*cross[0]+cross[1]*cross[1]+cross[2]*cross[2]);
            if (area > 1e-16) {
                if (emitted >= capacity) return -2;
                std::memcpy(output + emitted*21, a[0], 7*sizeof(double));
                std::memcpy(output + emitted*21+7, a[j], 7*sizeof(double));
                std::memcpy(output + emitted*21+14, a[j+1], 7*sizeof(double));
                ++emitted;
            }
        }
    }
    return emitted;
}
