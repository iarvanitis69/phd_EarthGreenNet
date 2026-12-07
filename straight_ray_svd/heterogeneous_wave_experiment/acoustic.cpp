#include <algorithm>
#include <cmath>
#include <vector>

// Constant-density scalar acoustic equation, fourth order in space.
extern "C" void propagate(int n, int nt, int nr, const float* courant,
                          const float* sponge, const float* pulse, int sx, int sy,
                          const float* source_weights, const int* receivers,
                          float* traces, int ns, const int* snapshot_steps, float* snapshots) {
    const int size = n*n;
    std::vector<float> prev(size), cur(size), next(size);
    int snapshot = 0;
    for (int step=0; step<nt; ++step) {
        for (int i=2; i<n-2; ++i) {
            for (int j=2; j<n-2; ++j) {
                const int k=i*n+j;
                const float near = cur[k-n]+cur[k+n]+cur[k-1]+cur[k+1];
                const float far = cur[k-2*n]+cur[k+2*n]+cur[k-2]+cur[k+2];
                const float lap = (16.f*near-far-60.f*cur[k])/12.f;
                next[k] = sponge[k]*(2.f*cur[k]-sponge[k]*prev[k]+courant[k]*lap);
            }
        }
        for (int i=0; i<2; ++i)
            for (int j=0; j<2; ++j)
                next[(sx+i)*n+sy+j] += pulse[step]*source_weights[2*i+j];
        prev.swap(cur);
        cur.swap(next);
        for (int r=0; r<nr; ++r)
            traces[step*nr+r] = cur[receivers[r]];
        if (snapshot<ns && step==snapshot_steps[snapshot]) {
            std::copy(cur.begin(), cur.end(), snapshots+snapshot*size);
            ++snapshot;
        }
    }
}
