#pragma once
#include "limits.hpp"
namespace est {
struct Trial: Aug {
    int nit=0;
    double peak=0.,response=0.;
    int status=0;
    int fixedDeg=0;
    int k0=4;bool runfast=true;
    Trial() {setup(4);}
    void setup(int n){
        k=k0=n;
        for(int j=0;j<n;j++)t[j]=.036*pow(14./.036,double(j)/(n-1));
    }
    Frame step(const Frame& in,const Model&M){
        int d=fixedDeg?fixedDeg:M.wdeg;
        Frame G=edge(in,M.A1,d,M.err);
        Frame z=G,U[121];
        for(int j=2;j<=M.n;j++){z=pair(z,G);U[j]=z;}
        return mix(U+2,M.n-1,M.p+2);
    }
    bool run(const Model&M,int lim=150,bool verbose=false){
        nit=0;peak=-1.e3;response=0.;
        if(M.skip){status=1;return true;}
        Frame E;
        E.add(.173,.23);
        int target=k0;
        for(int it=1;it<=lim;it++){
            double f=E.response();
            if(runfast){
                k=target;
                // use fewer features while the estimator is weak
                if(f<.12)k=2;
                else if(f<.205)k=min(k,3);
                t[0]=.61;
                if(k==2)t[1]=8.;
                else if(k==3){t[0]=.8;t[1]=4.;t[2]=26.;}
                else if(k==4){t[1]=1.8;t[2]=7.;t[3]=33.;}
                else {t[0]=.31;t[1]=1.2;t[2]=4.;t[3]=14.;t[4]=45.;}
            }
            E=step(E,M);nit=it;
            double v=E.response();response=v;
            double test=-1.e4;
            if(v>.114&&it%2==0){
                Frame V=edge(E,M.A0,fixedDeg?fixedDeg:M.wdeg,M.err);
                test=M.entropy(V,x,ell);
                peak=max(peak,test);
                if(test>0.){status=2;return true;}
            }
            if(verbose&&(it%10==0||it<6)){
                fprintf(stderr," %d %.9g %.9g n%d",it,v,test,E.n);
                for(int i=0;i<E.n;i++)fprintf(stderr,"  %.5g/%.5g",E.c[i]*E.c[i],E.a[i]);
                fprintf(stderr,"\n");
            }
            if(v<1.e-6||(it>8&&v<f*.9999)||(it>=14&&it%2==0&&abs(v-f)<2.e-8*f))break;
        }
        status=0;return false;
    }
};
}
