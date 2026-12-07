#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

extern "C" void propagate(int nx, int ny, int nz, int nt, int nr,
                          const float* courant, const float* loss, const float* pulse,
                          const int* ids, const float* weights, float* recording) {
    const std::ptrdiff_t plane = ny*nz;
    const std::ptrdiff_t size = nx*plane;
    std::vector<float> p(size), last(size), next(size);
    for (int t = 0; t < nt; ++t) {
        #pragma omp parallel for schedule(static)
        for (int x = 1; x < nx-1; ++x) {
            for (int y = 1; y < ny-1; ++y) {
                for (int z = 1; z < nz-1; ++z) {
                    const auto i = x*plane+y*nz+z;
                    const float lap = p[i-plane]+p[i+plane]+p[i-nz]+p[i+nz]+p[i-1]+p[i+1]-6*p[i];
                    next[i] = (2*p[i]-(1-loss[i])*last[i]+courant[i]*lap)/(1+loss[i]);
                }
            }
        }
        for (int k = 0; k < 8; ++k)
            next[ids[k]] += pulse[t]*weights[k];
        for (int r = 0; r < nr; ++r) {
            float sample = 0;
            for (int k = 0; k < 8; ++k)
                sample += next[ids[(r+1)*8+k]]*weights[(r+1)*8+k];
            recording[t*nr+r] = sample;
        }
        last.swap(p);
        p.swap(next);
    }
}
