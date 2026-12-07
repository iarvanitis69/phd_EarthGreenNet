#include <algorithm>
#include <cmath>

extern "C" void accumulate_moments(const double* paths, const int* counts,
                                   int events, int capacity, int nx, int nz,
                                   double dx, double dz, double* output) {
    for (int e=0; e<events; ++e) {
        const double* path=paths+2*e*capacity;
        for (int i=0; i<counts[e]-1; ++i) {
            double x=path[2*i], z=path[2*i+1];
            double ux=path[2*i+2]-x, uz=path[2*i+3]-z;
            const double length=std::hypot(ux,uz);
            if (!(length>0)) continue;
            const double cos2=(ux*ux-uz*uz)/(length*length);
            const double sin2=2*ux*uz/(length*length);
            // The midpoint path step and the final link are shorter than a
            // voxel edge. Each segment therefore crosses at most one face
            // per dimension; these are the Siddon splitting parameters.
            double cuts[4]={0.,1.,0.,0.};
            int n=2;
            auto split = [&](double q,double u,double spacing,int size) {
                if (u==0.) return;
                int a=int(std::floor(q/spacing));
                int b=int(std::floor((q+u)/spacing));
                if (a==b) return;
                int face=std::max(a,b);
                if (face<=0 || face>=size) return;
                double t=(face*spacing-q)/u;
                if (t>0 && t<1) cuts[n++]=t;
            };
            split(x,ux,dx,nx);
            split(z,uz,dz,nz);
            std::sort(cuts,cuts+n);
            for (int k=0;k<n-1;++k) {
                double midpoint=(cuts[k]+cuts[k+1])/2;
                int ix=std::clamp(int(std::floor((x+midpoint*ux)/dx)),0,nx-1);
                int iz=std::clamp(int(std::floor((z+midpoint*uz)/dz)),0,nz-1);
                double l=(cuts[k+1]-cuts[k])*length;
                double* cell=output+3*((e*nx+ix)*nz+iz);
                cell[0]+=l; cell[1]+=l*cos2; cell[2]+=l*sin2;
            }
        }
    }
}
