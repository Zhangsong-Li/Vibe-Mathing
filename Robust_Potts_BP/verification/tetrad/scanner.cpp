#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
// For a symmetric matrix in upper triangle order, first bound all pair
// products and then allow a multiple of the diagonal product for rounding.
static inline bool valid(double a,double b,double c,double d,double e,double f) {
    double ad=a*d,cf=c*c,be=b*b,ee=e*e;
    return a>0 && d>0 && f>0 && ad>be && a*f>cf && d*f>ee
          && (ad-be)*f+(2*b*c*e-a*ee-d*cf)>2.e-12*(ad*f);
}
extern "C" std::size_t signs(std::size_t n,std::size_t k,
 const double *__restrict v,const double *__restrict y,const double *__restrict tol,
 std::size_t limit,std::int64_t* bag,std::int64_t* hits){
    std::size_t used=0;
    for (std::size_t i=0;i<n;++i){
        const double u=y[3*i],w=y[3*i+1],z=y[3*i+2];
        for(std::size_t j=0;j<k;++j){
            const double *p=v+6*k*i+j;
            const double t=tol[j];
            if(!valid(p[0]-u*t,p[k],p[2*k],p[3*k]-w*t,p[4*k],p[5*k]-z*t)){
                if (used<limit) bag[used++]=(std::int64_t)(i*k+j);
                ++hits[j];
            }
        }
    }
    return used;
}
extern "C" int strictdot(std::size_t n,std::size_t s,std::size_t k,
 const double *__restrict a,const double *__restrict b,double *__restrict v){
    for (std::size_t i=0;i<n;i++){
        const double* p=a+i*s;
        for (std::size_t j=0;j<k;j++)v[i*k+j]=0.;
        for (std::size_t r=0;r<s;r++){
            const double t=p[r];
            for(std::size_t j=0;j<k;j++)v[i*k+j]+=t*b[r*k+j];
        }
    }
    return 0;
}
// Test the six scalar Bernstein coefficients per direction, including
// restriction of the interval to [0,r].  A separate tolerance for each
// column bounds rounding, interpolation and dot products.
extern "C" int curves(std::size_t n, std::size_t k,
 const double* __restrict v,const double* __restrict r, const double* __restrict tol,
 double* __restrict low, std::size_t step){
    for(std::size_t i=0;i<n;i++){
        const double u=r[i],w=1.-u,uw=2.*u*w,uu=u*u,ww=w*w;
        const double *x=v+6*k*i,*t=tol+step*i;
        for (int h=0;h<2;h++) {
            const double *p=x+3*k*h;
            for(std::size_t j=0;j<k;j++){
                const double a=p[j],b=p[j+k],c=p[j+2*k];
                const double d=w*a+u*b,e=ww*a+uw*b+uu*c;
                const double m=std::min(std::min(a,d),e)-t[j];
                low[j]=std::min(m,low[j]);
            }
        }
    }
    return 0;
}
// Training-only routine. Return, per column, the minimum relative
// to a common known positive direction. The checker never calls this.
extern "C" int ratios(std::size_t n, std::size_t k, const double* __restrict y,
 const double* __restrict r, const double* __restrict scale, double* __restrict low, double* __restrict vmin){
    double base=1.e240;
    for(std::size_t i=0;i<n;i++){
        const double u=r[i],w=1.-u,uw=2.*u*w,uu=u*u,ww=w*w;
        const double *p=y+6*k*i;
        for(int z=0;z<2;z++){
            p=y+(6*i+3*z)*k;
            double x=0,y0=0,z0=0;
            for(std::size_t j=0;j<k;j++){
                x+=scale[j]*p[j];y0+=scale[j]*p[j+k];z0+=scale[j]*p[j+2*k];
            }
            double h1=x,h2=x*w+u*y0,h3=x*ww+uw*y0+uu*z0;
            if(h1<base)base=h1;
            if(h2<base)base=h2;
            if(h3<base)base=h3;
            const double m1=1./h1,m2=1./h2,m3=1./h3;
            for(std::size_t j=0;j<k;j++){
                const double a=p[j],b=p[j+k],c=p[j+2*k];
                const double d=w*a+u*b,e=ww*a+uw*b+uu*c;
                const double m=std::min(std::min(a*m1,d*m2),e*m3);
                low[j]=std::min(m,low[j]);
            }
        }
    }
    *vmin=base;
    return 0;
}
extern "C" int clipped(std::size_t n,std::size_t k,double* __restrict v,const double* __restrict r,
 std::size_t ng,const std::int64_t* __restrict starts){
    for(std::size_t i=0;i<n;i++){
        const double u=r[i],w=1.-u,uw=2.*u*w,uu=u*u,ww=w*w;
        if(u==1.)continue;
        for(int m=0;m<6;m++){
            double* p=v+(6*i+m)*k;
            for(std::size_t j=0;j<ng;j++){
                double *x=p+starts[j];
                x[2]=ww*x[0]+uw*x[1]+uu*x[2];
                x[1]=w*x[0]+u*x[1];
            }
        }
    }
    return 0;
}
