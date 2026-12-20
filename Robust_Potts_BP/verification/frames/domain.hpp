#pragma once
#include "frames.hpp"
namespace est {
struct I{
    double l,h;
    I(double v=0.):l(v),h(v){}
    I(double a,double b):l(a),h(b){require(a<=b&&a>-1.e90&&b<1.e90,"interval");}
};
inline double lo(double x){return nextafter(x,-INFINITY);}
inline double hi(double x){return nextafter(x,INFINITY);}
inline I operator+(I a,I b){return {lo(a.l+b.l),hi(a.h+b.h)};}
inline I operator-(I a,I b){return {lo(a.l-b.h),hi(a.h-b.l)};}
inline I operator*(I a,I b){
    if(a.l>=0.&&b.l>=0.)return {lo(a.l*b.l),hi(a.h*b.h)};
    return {lo(min({a.l*b.l,a.h*b.l,a.l*b.h,a.h*b.h})),hi(max({a.l*b.l,a.h*b.l,a.l*b.h,a.h*b.h}))};
}
inline I operator/(I a,I b){
    require(b.l>0.,"denominator");
    if(a.l>=0.)return {lo(a.l/b.h),hi(a.h/b.l)};
    return a*I(lo(1./b.h),hi(1./b.l));
}
inline I root(I a){
    require(a.l>=0.,"square root");
    double u=lo(sqrt(a.l)),v=hi(sqrt(a.h));
    if(a.l==0.)u=0.;
    for(int i=0;i<6&&u>0.&&hi(u*u)>a.l;i++)u=lo(u);
    for(int i=0;i<6&&lo(v*v)<a.h;i++)v=hi(v);
    require((u==0.||hi(u*u)<=a.l)&&lo(v*v)>=a.h,"square-root check");
    return {u,v};
}
struct End{
    I h,B,alpha,ca,L;
    explicit End(double w){
        require(w>=0.&&w<=72.,"domain");
        // L=(exp(w)-1)/w. H=(exp(w)-L)/w. R=(L-1)/w.
        I U,V,Z;
        // Positive series through degree 240, residual inside initial term
        // is treated below by an absolute bound on the final series.
        
        for(int i=240;i>=0;i--){
            U=(1.+w*U)/(i+1.);
            V=((i+1.)+w*V)/(i+2.);
            Z=(1.+w*Z)/(i+2.);
        }
        const I tail(0.,1.e-23);
        L=U+tail;
        I H=V+tail,R=Z+tail;
        h=root(L/(1.+w*L));B=H/L;alpha=1./L;ca=w*R/L;
    }
};
struct Cell{
    double a,b,u,v;
    int depth=0;
};
struct Model{
    double p[121]={},A0[12],A1[12],err;
    double bmin,dmax,Rmax,Cmin;
    double hmin,hlow,olow,zlo;
    bool skip=false;
    int n,wdeg;
    Model(Cell box,bool force=false){
        auto [a,b,u,v,j]=box;
        require(0.<=a&&a<=b&&b<=72.&&u>=0.03125&&u<=v&&v<=1.,"box");
        End e(a),f(b);
        double H=min(1.,e.h.h),h=f.h.l;
        I lmin=1.-I(v)*(1.-I(h)),lmax=1.-I(u)*(1.-I(H));
        hmin=lmin.l;hlow=h;
        if(!force&&(lmax.h<.15||((1.-I(v))/I(H)+v).l>1.224745)){skip=true;return;}
        require(hmin>.09&&hmin<=1.,"positive channel");
        I B=f.B.h,L=e.B.l;
        I T=root(1.-B);
        bmin=(I(u)*L/(1.+I(H))).l;
        dmax=hi(1.-hmin);
        Rmax=(B/(1.+I(h))*(1.+I(H)*(1.-I(u))/lmax)).h;
        Cmin=(I(u)*(T+h)*(T+h)/B/(1.+I(h))).l;
        olow=(I(u)*h*(I(h)+1./root(1.-L))/lmax/(1.+I(h))).l;
        zlo=1.-olow;
        // Truncate the number of children. Terms omitted send no information.
        n=0;
        if(a==0.){
            n=2;p[2]=1.;
        }else{
            I coeff=I(a)/(2.*(e.L-1.));
            for(int i=2;i<=120;i++){
                require(coeff.l>=0.&&coeff.h>0.,"count mass");
                p[i]=lo(sqrt(coeff.l)*(1.-1.e-14));
                require(p[i]>=0.&&hi(p[i]*p[i])<=coeff.l,"mixture weight");
                n=i;
                if(i>a&&coeff.h<5.e-11)break;
                coeff=coeff*a/(i+1.);
            }
        }
        // Lower experiments. Both series use the same cell parameters.
        I y=hmin,M=1.,A=0.;
        err=1.e-14;
        I nu=I(v)/(2.*y);
        for(int i=1;i<=11;i++){
            A=A+M;M=M*y;
            I r;
            if(b<=.00390625||!a)r=1./(1.+nu*i);
            else r=e.ca/(e.ca+e.alpha*(1.-y)*A);
            I t=r*M;
            A0[i]=(r.l+r.h)*.5;A1[i]=(t.l+t.h)*.5;
            err=max({err,2.e-14+4.*(r.h-r.l),2.e-14+4.*(t.h-t.l)});
        }
        wdeg=(a>=10.||(hmin>.9975&&v<.23))?1:a>6.?2:3;
        require(err<1.e-9&&bmin>0.,"edge moments");
    }
    // Return positive only after testing a single raw variance pair (A,B).
    double passes(double A,double B)const{
        I leading=1.-I(A)*Rmax;
        if(leading.l<=0.|| (olow<1. && hi(A-1.)>=Cmin))return -10.;
        I linear=I(A)*bmin-dmax-I(B)*Rmax;
        I margin=linear+2.*root(leading*B*bmin);
        return min(leading.l,margin.l);
    }
    double entropy(const Frame&E,double x,double x0=0.)const{
        double val=-100.;
        for(double t=.01;t<=1.e4;t*=1.25){
            double a=0.,b=0.,z=0.;
            for(int i=0;i<E.n;i++){
                double f=E.c[i]/(E.a[i]*t+(1.+x)*(1.-E.a[i]));
                require(f>=0.&&f<=200.,"last feature");
                a+=E.a[i]*f*f;b+=(1.-E.a[i])*f*f;z+=f*E.c[i];
            }
            if(z<1.e-12)continue;
            a=((a-x0*b)+2.e-13*(a+b))/(z*z)*(1.+1.e-12)+1.e-16;
            if(a<=0.)continue;
            b=b*(1.+x)/(z*z)*(1.+1.e-12)+1.e-16;
            double v=passes(a,b);
            val=max(val,v);
            if(v>.01)break;
        }
        return val;
    }
};
struct Trial:FrameBuilder{
    int nit=0;
    double peak=0.,response=0.;
    int status=0;
    int fixedDeg=0;
    Frame step(const Frame& in,const Model& M){
        Frame G=edge(in,M.A1,fixedDeg?fixedDeg:M.wdeg,M.err);
        Frame z=G,U;
        for(int j=2;j<=M.n;j++){
            z=pair(z,G);
            for(int h=0;h<z.n;h++)U.add(max(0.,lo(z.c[h]*M.p[j])),z.a[h]);
        }
        return compact(U);
    }
    bool run(const Model&M,int lim=400,bool verbose=false){
        nit=0;peak=-1.e3;response=0.;
        if(M.skip){status=1;return true;}
        Frame E;
        E.add(.02222,.5);
        for(int it=1;it<=lim;it++){
            double f=E.response();
            k=f<.012?3:4;
            E=step(E,M);
            nit=it;
            double v=E.response();
            response=v;
            double test=-1.e4;
            if(v>.09&&it%2==0){
                Frame V=edge(E,M.A0,fixedDeg?fixedDeg:M.wdeg,M.err);
                test=M.entropy(V,x,ell);
                peak=max(peak,test);
                if(test>0.){status=2;return true;}
            }
            if(verbose&&(it%10==0||it<6)){
                fprintf(stderr," %d %.9g %.9g n%d",it,v,test,E.n);
                for(int i=0;i<E.n;i++)fprintf(stderr,"  %.4g/%.4g",E.c[i]*E.c[i],E.a[i]);
                fprintf(stderr,"\n");
            }
            if(v<1.e-6||(it>=10&&v<f*.9995)||(it>=14&&it%2==0&&abs(v-f)<3.e-8*f))break;
        }
        status=0;return false;
    }
};
}
