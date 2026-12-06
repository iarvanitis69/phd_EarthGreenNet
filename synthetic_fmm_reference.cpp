// Compiled execution of incremental_eikonal_inversion.eikonal's SAME Godunov FMM.
// No gradients, new numerical stencil, approximate ray or neural network.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

using I = std::int64_t;
struct Grid {I nx,ny,nz; I stride[3]; I size[3]; const double* inv;};

static int local_update(const Grid& g,I i,const double* t,const double* s,
                        const unsigned char* accepted,double& value,I* parents) {
    I coord[3]={i/g.stride[0],(i%g.stride[0])/g.nz,i%g.nz};
    std::tuple<double,double,I> vals[3]; int n=0;
    for(int ax=0;ax<3;++ax){
        I best=-1;
        if(coord[ax]>0){I p=i-g.stride[ax];
            if(std::isfinite(t[p])&&(!accepted||accepted[p]))best=p;}
        if(coord[ax]+1<g.size[ax]){I p=i+g.stride[ax];
            if(std::isfinite(t[p])&&(!accepted||accepted[p])&&
               (best<0||std::make_pair(t[p],p)<std::make_pair(t[best],best)))best=p;}
        if(best>=0)vals[n++]=std::make_tuple(t[best],g.inv[ax],best);
    }
    std::sort(vals,vals+n);value=INFINITY;
    if(n==0)return 0;
    double offset=std::get<0>(vals[0]),aa=0.,bb=0.,cc=0.;
    for(int k=0;k<n;++k){
        double v=std::get<0>(vals[k]),f=std::get<1>(vals[k]),shift=v-offset;
        parents[k]=std::get<2>(vals[k]);aa+=f;bb+=shift*f;cc+=shift*shift*f;
        value=offset+(bb+std::sqrt(std::max(0.,bb*bb-aa*(cc-s[i]*s[i]))))/aa;
        if(k+1==n||value<=std::get<0>(vals[k+1]))return k+1;
    }
    return n;
}

extern "C" int godunov_stencil(I nx,I ny,I nz,const double* inv,I i,
    const double* times,const double* slow,const unsigned char* accepted,double* value,I* parents){
    Grid g{nx,ny,nz,{ny*nz,nz,1},{nx,ny,nz},inv};
    return local_update(g,i,times,slow,accepted,*value,parents);
}

extern "C" int godunov_fmm(I nx,I ny,I nz,const double* inv,const double* slow,
    I nseeds,const I* seeds,const double* seed_times,double* times,I* parents){
    Grid g{nx,ny,nz,{ny*nz,nz,1},{nx,ny,nz},inv}; I n=nx*ny*nz;
    std::fill(times,times+n,INFINITY);std::fill(parents,parents+3*n,I(-1));
    std::vector<unsigned char> accepted(n,0);
    for(I k=0;k<nseeds;++k){times[seeds[k]]=seed_times[k];accepted[seeds[k]]=1;}
    using Item=std::pair<double,I>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
    auto update=[&](I i){
        if(accepted[i])return;
        double value;I ps[3]={-1,-1,-1};
        int count=local_update(g,i,times,slow,accepted.data(),value,ps);
        if(value<times[i]){times[i]=value;for(int j=0;j<3;++j)parents[3*i+j]=j<count?ps[j]:-1;
            heap.emplace(value,i);}
    };
    auto neighbors=[&](I i){
        I coord[3]={i/g.stride[0],(i%g.stride[0])/nz,i%nz};
        for(int ax=0;ax<3;++ax){
            if(coord[ax]>0)update(i-g.stride[ax]);
            if(coord[ax]+1<g.size[ax])update(i+g.stride[ax]);}
    };
    for(I k=0;k<nseeds;++k)neighbors(seeds[k]);
    while(!heap.empty()){
        auto [value,i]=heap.top();heap.pop();
        if(accepted[i]||value!=times[i])continue;
        accepted[i]=1;neighbors(i);
    }
    for(I i=0;i<n;++i)if(!accepted[i]||!std::isfinite(times[i]))return 1;
    return 0;
}

extern "C" int godunov_repair(I nx,I ny,I nz,const double* inv,const double* slow,
    const double* previous_s,const double* previous_t,const I* previous_p,
    I nseeds,const I* seeds,const double* seed_times,double fraction,double tolerance,
    I max_relaxations,double* times,I* parents,unsigned char* recomputed){
    Grid g{nx,ny,nz,{ny*nz,nz,1},{nx,ny,nz},inv};I n=nx*ny*nz;
    std::vector<std::vector<I>> children(n);
    for(I i=0;i<n;++i)for(int j=0;j<3;++j)if(previous_p[3*i+j]>=0)children[previous_p[3*i+j]].push_back(i);
    std::deque<I> queue;
    for(I i=0;i<n;++i)if(slow[i]!=previous_s[i])queue.push_back(i);
    for(I j=0;j<nseeds;++j)if(seed_times[j]!=previous_t[seeds[j]])queue.push_back(seeds[j]);
    std::fill(recomputed,recomputed+n,0);I invalid_count=0;
    while(!queue.empty()){
        I i=queue.front();queue.pop_front();if(recomputed[i])continue;
        recomputed[i]=1;++invalid_count;for(I other:children[i])queue.push_back(other);
    }
    if(double(invalid_count)/double(n)>fraction)return 1;
    std::copy(previous_t,previous_t+n,times);std::copy(previous_p,previous_p+3*n,parents);
    for(I i=0;i<n;++i)if(recomputed[i]){times[i]=INFINITY;for(int j=0;j<3;++j)parents[3*i+j]=-1;}
    std::vector<unsigned char> seed_mask(n,0);
    for(I j=0;j<nseeds;++j){I i=seeds[j];seed_mask[i]=1;times[i]=seed_times[j];
        for(int k=0;k<3;++k)parents[3*i+k]=-1;}
    using Item=std::pair<double,I>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
    auto update=[&](I i){
        if(seed_mask[i])return;
        double value;I ps[3]={-1,-1,-1};int count=local_update(g,i,times,slow,nullptr,value,ps);
        if(value<times[i]-tolerance){times[i]=value;recomputed[i]=1;
            for(int j=0;j<3;++j)parents[3*i+j]=j<count?ps[j]:-1;heap.emplace(value,i);}
    };
    auto neighbors=[&](I i){
        I coord[3]={i/g.stride[0],(i%g.stride[0])/nz,i%nz};
        for(int ax=0;ax<3;++ax){if(coord[ax]>0)update(i-g.stride[ax]);
            if(coord[ax]+1<g.size[ax])update(i+g.stride[ax]);}
    };
    const std::vector<unsigned char> invalid(recomputed,recomputed+n);
    for(I i=0;i<n;++i)if(invalid[i]&&!seed_mask[i])update(i);
    for(I j=0;j<nseeds;++j)neighbors(seeds[j]);
    I updates=0;
    while(!heap.empty()){
        auto [value,i]=heap.top();heap.pop();if(value!=times[i])continue;
        if(++updates>n*max_relaxations)return 2;neighbors(i);
    }
    for(I i=0;i<n;++i){
        if(!std::isfinite(times[i]))return 3;
        if(seed_mask[i])continue;
        double value;I ps[3]={-1,-1,-1};int count=local_update(g,i,times,slow,nullptr,value,ps);
        if(!std::isfinite(value)||std::abs(value-times[i])>std::max(10*tolerance,1.e-10))return 3;
        for(int j=0;j<3;++j)parents[3*i+j]=j<count?ps[j]:-1;
    }
    return 0;
}

static double norm3(const double* x){return std::sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);}
static double trilinear(I ny,I nz,const double* times,const double* point,
    const I* shape,const double* origin,const double* spacing,double* gradient){
    I base[3];double fraction[3];
    for(int ax=0;ax<3;++ax){double q=std::min(double(shape[ax]-1),std::max(0.,(point[ax]-origin[ax])/spacing[ax]));
        base[ax]=std::min(I(std::floor(q)),shape[ax]-2);fraction[ax]=q-base[ax];gradient[ax]=0.;}
    double value=0.;
    for(int b0=0;b0<2;++b0)for(int b1=0;b1<2;++b1)for(int b2=0;b2<2;++b2){
        int bits[3]={b0,b1,b2};double terms[3];
        for(int ax=0;ax<3;++ax)terms[ax]=bits[ax]?fraction[ax]:1-fraction[ax];
        double v=times[((base[0]+b0)*ny+base[1]+b1)*nz+base[2]+b2];
        value+=v*(terms[0]*terms[1]*terms[2]);
        for(int ax=0;ax<3;++ax){double w=bits[ax]?1.:-1.;
            for(int other=0;other<3;++other)if(other!=ax)w*=terms[other];gradient[ax]+=v*w/spacing[ax];}
    }
    return value;
}

extern "C" I curved_trace(I nx,I ny,I nz,const double* times,const double* origin,const double* spacing,
    const double* source,const double* receiver,double step_fraction,double source_radius,I max_steps,I backtracks,double* path){
    I shape[3]={nx,ny,nz};double point[3],delta[3];I count=1;
    for(int ax=0;ax<3;++ax){point[ax]=receiver[ax];path[ax]=point[ax];}
    double step=step_fraction*std::min({spacing[0],spacing[1],spacing[2]});double radius=source_radius*norm3(spacing);
    for(I i=0;i<max_steps;++i){
        for(int ax=0;ax<3;++ax)delta[ax]=point[ax]-source[ax];
        if(norm3(delta)<=radius){for(int ax=0;ax<3;++ax)path[3*count+ax]=source[ax];return count+1;}
        double grad[3];double current=trilinear(ny,nz,times,point,shape,origin,spacing,grad),norm=norm3(grad);
        if(!std::isfinite(norm)||norm<1.e-14)return -1;
        bool accepted=false;
        for(I bt=0;bt<backtracks;++bt){
            double trial[3],unused[3];
            for(int ax=0;ax<3;++ax)trial[ax]=std::min(origin[ax]+(shape[ax]-1)*spacing[ax],
                std::max(origin[ax],point[ax]-step*std::pow(.5,double(bt))*grad[ax]/norm));
            double value=trilinear(ny,nz,times,trial,shape,origin,spacing,unused);
            if(value<current-1.e-14){for(int ax=0;ax<3;++ax){point[ax]=trial[ax];path[3*count+ax]=point[ax];}
                ++count;accepted=true;break;}
        }
        if(!accepted)return -2;
    }
    return -3;
}

extern "C" int curved_voxel_lengths(I nx,I ny,I nz,const double* origin,const double* spacing,
    I count,const double* path,double* lengths){
    I shape[3]={nx,ny,nz};std::vector<long double> sums(nx*ny*nz,0.);
    for(I segment=0;segment+1<count;++segment){
        const double* start=path+3*segment;const double* end=start+3;double delta[3];
        for(int ax=0;ax<3;++ax)delta[ax]=end[ax]-start[ax];double distance=norm3(delta);if(distance==0.)continue;
        std::vector<double> cuts{0.,1.};
        for(int ax=0;ax<3;++ax){if(delta[ax]==0.)continue;
            for(I face=1;face<shape[ax];++face){double f=(origin[ax]+face*spacing[ax]-start[ax])/delta[ax];
                if(f>0.&&f<1.)cuts.push_back(f);}}
        std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        for(std::size_t j=0;j+1<cuts.size();++j){I cell[3];
            for(int ax=0;ax<3;++ax){double mid=start[ax]+(cuts[j]+cuts[j+1])*.5*delta[ax];
                cell[ax]=std::min(shape[ax]-1,std::max(I(0),I(std::floor((mid-origin[ax])/spacing[ax]))));}
            sums[(cell[0]*ny+cell[1])*nz+cell[2]]+=distance*(cuts[j+1]-cuts[j]);}
    }
    for(I i=0;i<nx*ny*nz;++i)lengths[i]=double(sums[i]);return 0;
}
