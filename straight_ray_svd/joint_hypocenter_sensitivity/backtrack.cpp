#include <algorithm>
#include <cmath>

static void interpolate(const double* gradient, int n, double dx,
                        double x, double z, double& gx, double& gz) {
    double u = x/dx, v = z/dx;
    int i = std::clamp(int(std::floor(u)), 0, n-2);
    int j = std::clamp(int(std::floor(v)), 0, n-2);
    double a = u-i, b = v-j;
    auto g = [gradient,n](int r,int c,int k) { return gradient[2*(r*n+c)+k]; };
    auto sample = [&](int k) {
        return (1-a)*(1-b)*g(i,j,k)+(1-a)*b*g(i,j+1,k)+a*(1-b)*g(i+1,j,k)+a*b*g(i+1,j+1,k);
    };
    gx=sample(0); gz=sample(1);
}

extern "C" int trace_paths(const double* gradient, int n, double dx,
                           const double* starts, int events, const double* station,
                           int capacity, double* output, int* lengths) {
    for (int e=0; e<events; ++e) {
        double x = starts[2*e], z = starts[2*e+1];
        double* path = output + 2*e*capacity;
        for (int k=0; k<capacity-1; ++k) {
            path[2*k]=x; path[2*k+1]=z;
            if (std::hypot(x-station[0],z-station[1]) < 2*dx) {
                path[2*k+2]=station[0]; path[2*k+3]=station[1];
                lengths[e]=k+2;
                break;
            }
            double gx,gz;
            interpolate(gradient,n,dx,x,z,gx,gz);
            double norm=std::hypot(gx,gz);
            if (!(norm>1e-12)) return 1;
            double mx=x-dx/4*gx/norm, mz=z-dx/4*gz/norm;
            if (mx<0 || mz<0 || mx>dx*(n-1) || mz>dx*(n-1)) return 2;
            interpolate(gradient,n,dx,mx,mz,gx,gz);
            norm=std::hypot(gx,gz);
            if (!(norm>1e-12)) return 1;
            x-=dx/2*gx/norm; z-=dx/2*gz/norm;
        }
        if (!lengths[e]) return 3;
    }
    return 0;
}
