// Analytic homogeneous arrivals and the VERIFIED Verification_1 source map.
// No optimizer, adjoint, finite differences, penalties, or voxel parameters.
#include <cmath>
#include <algorithm>

extern "C" int evaluate(const double* x, int n, int stations_n, double fixed_v,
 const double* center, const double* radius, const double* lower, const double* upper,
 const double* core, const double* time_middle, const double* time_half,
 const double* anchor, const double* stations, const double* observed_relative,
 const unsigned char* mask, double* value, double* gradient, double* hypotheses,
 double* event_losses) {
 const bool fixed = fixed_v > 0.;
 const double v = fixed ? fixed_v : x[4*n];
 if (!std::isfinite(v) || v <= 0.) return 1;
 *value = 0.; double grad_v = 0.;
 for (int e=0;e<n;++e) {
  const double* u=x+4*e; const double R=radius[e];
  double b[3], Jb[3][3]={{0.}}, Jd[3][3]={{R,0.,0.},{0.,R,0.},{0.,0.,R}};
  for(int i=0;i<3;++i) {
   int j=(i+1)%3,k=(i+2)%3;
   double root=std::sqrt(1.-.5*(u[j]*u[j]+u[k]*u[k])+u[j]*u[j]*u[k]*u[k]/3.);
   b[i]=u[i]*root; Jb[i][i]=root;
   Jb[i][j]=u[i]*u[j]*(-1.+2.*u[k]*u[k]/3.)/(2.*root);
   Jb[i][k]=u[i]*u[k]*(-1.+2.*u[j]*u[j]/3.)/(2.*root);
  }
  double norm=std::sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]), disp[3];
  for(int i=0;i<3;++i) disp[i]=R*b[i];
  if(norm>core[e]) {
   double d[3], length=R; int active=-1;
   for(int i=0;i<3;++i) {
    d[i]=b[i]/norm;
    if(std::abs(d[i])>1.e-15) {
     double face=(d[i]>=0. ? upper[3*e+i]-center[3*e+i] : lower[3*e+i]-center[3*e+i]);
     double t=face/d[i]; if(t<length) {length=t;active=i;}
    }
   }
   double ell=length/R, c=core[e], slope=(ell-c)/(1.-c), rho=c+(norm-c)*slope;
   double gradell[3]={0.,0.,0.}, gradrho[3];
   if(active>=0) for(int j=0;j<3;++j) gradell[j]=ell*(d[j]/norm-(j==active ? 1./b[active] : 0.));
   for(int j=0;j<3;++j) gradrho[j]=slope*d[j]+(norm-c)/(1.-c)*gradell[j];
   for(int i=0;i<3;++i) {
    disp[i]=R*rho*d[i];
    for(int j=0;j<3;++j) Jd[i][j]=R*((rho/norm)*((i==j ? 1.:0.)-d[i]*d[j])+d[i]*gradrho[j]);
   }
  }
  double h[4], J[3][3]={{0.}}, gx[3]={0.,0.,0.}, grt=0., loss=0.;
  for(int i=0;i<3;++i) {
   h[i]=center[3*e+i]+disp[i];
   for(int j=0;j<3;++j) for(int k=0;k<3;++k) J[i][j]+=Jd[i][k]*Jb[k][j];
  }
  h[3]=time_middle[e]+time_half[e]*u[3];
  for(int s=0;s<stations_n;++s) {
   if(!mask[e*stations_n+s]) continue;
   double delta[3]; for(int i=0;i<3;++i) delta[i]=h[i]-stations[3*s+i];
   double dist=std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]);
   double residual=(time_middle[e]-anchor[e])+time_half[e]*u[3]+dist/v-observed_relative[e*stations_n+s];
   loss+=residual*residual; grt+=2.*residual;
   double weight=2.*residual/(v*std::max(dist,1.e-14));
   for(int i=0;i<3;++i) gx[i]+=weight*delta[i];
   grad_v-=2.*residual*dist/(v*v);
  }
  *value+=loss;
  for(int j=0;j<3;++j) {gradient[4*e+j]=0.;for(int i=0;i<3;++i) gradient[4*e+j]+=J[i][j]*gx[i];}
  gradient[4*e+3]=time_half[e]*grt;
  if(hypotheses) for(int j=0;j<4;++j) hypotheses[4*e+j]=h[j];
  if(event_losses) event_losses[e]=loss;
 }
 if(!fixed) gradient[4*n]=grad_v;
 return std::isfinite(*value) ? 0 : 2;
}
