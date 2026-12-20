#pragma once
#include "kernel.hpp"
// Two independent Poisson counts with different likelihood ratios.
constexpr int q=5;
struct Mark {
    I h,x,mu;
    int L,H;
    vector<double> weights;
    void init(int T,int S){
        if(!T){
            check(S==0,38);h=1.;x=0.;mu=0.;L=H=0;weights={1.};return;
        }
        check(1000000<=T&&4*T<100000000&&0<S&&S<=151000000,39);
        I t=I(T)/den;
        x=q*t/(1.+t);
        h=nlog(I(den-4*T)/I(den+T));
        mu=I(S)/den*(q-x)/x/x;
        initweights();
    }
    void fromx(I X,int S){
        check(0<=S&&S<=180000000&&X.a>.14&&X.b<.92,63);
        x=X;h=nlog(1.-x);
        if(!S){mu=0.;L=H=0;weights={1.};return;}
        mu=I(S)/den*(q-x)/x/x;
        initweights();
    }
    void initweights(){
        check(0.<mu.a&&mu.b<=800.&&.04<h.a&&h.b<12.,40);
        L=0;H=int(mu.b+16.*sqrt(mu.b)+155.);
        check(H<=1500&&down((H-mu.b)*(H-mu.b))>=up(256.*(mu.b+(H-mu.b)/3.))+1.,41);
        int mode=int(mu.a);
        vector<I> p(H+1);
        p[mode]=1.;
        for(int j=mode-1;j>=0;j--)p[j]=(p[j+1]*(j+1))/mu;
        for(int j=mode+1;j<=H;j++)p[j]=(p[j-1]*mu)/j;
        I sum=0.;for(I v:p)sum=sum+v;
        while(L<H&&(p[L]/sum).b<1.e-49)L++;
        while(H>L&&(p[H]/sum).b<1.e-49)H--;
        weights.resize(H-L+1);
        for(int j=L;j<=H;j++){
            I f=p[j]/sum;
            check(f.a>0.&&f.b<=up(f.a*(1.+1.e-11)),42);
            weights[j-L]=mid(f);
        }
    }
};
// e^z for -240 <= z <= 14. Binary64, with no contraction.
inline double quick(double z){
    double a=z/2048.,b=1.;
    for(int k=15;k>=1;k--)b=1.+a*b/k;
    for(int k=0;k<11;k++)b*=b;
    return b;
}
struct Mesh2 {
    Mark a,b;
    I step,off;
    int J,L,H,j0;
    vector<double> w;
    void init(int t,int s,int u,int r,double target,double limit){
        a.init(t,s);b.init(u,r);
        check(t&&s&&s+r<=152000000,43);
        if(a.mu.b<b.mu.b)swap(a,b);
        grid(target,limit);
    }
    void grid(double target,double limit){
        J=max(1,int(a.h.b/target)+1);
        step=a.h/J;
        check(J<=96&&step.a>=.04&&step.b<=target,44);
        off=a.mu*a.x+b.mu*b.x;
        check(off.a>=-1.e-50&&off.b<90.,45);
        // w_i = i step - off
        L=int((off.a-limit)/step.b)-2;
        H=int((off.b+limit)/step.a)+1;
        while((L*step-off).b> -limit)L--;
        check((H*step-off).a>=limit&&L>=-1800&&H<=3800,46);
        w.resize(H-L+1);
        I c=exponential(0.-(L*step-off));
        I r0=exponential(0.-step);
        check(c.b<5.e19&&r0.b<1.,47);
        for(int i=L;i<=H;i++){
            I z=step*c;
            check(z.b<=up(z.a*(1.+1.e-8)),48);
            w[i-L]=(z.a+z.b)*.5;
            if(i<H)c=c*r0;
        }
    }
    // For each separate scale c compute G_j(c) on the whole mesh.
    // The value in slot j is divided by j!.
    template<int D> using Arr=array<double,D+1>;
    template<int D>
    void calc(I c,vector<Arr<D>>&result){
        check(.001<=c.a&&c.b<=2.,49);
        int i0=L-a.H*J,i1=H-a.L*J;
        vector<Arr<D>> acc(i1-i0+1);
        // Check the error incurred by using midpoint log arguments.
        double r=max(abs(i0),abs(i1))*(step.b-step.a)+b.H*(b.h.b-b.h.a);
        check(r<=3.e-11,50);
        check(c.b<=up(c.a*(1.+1.e-12)),51);
        double u0=(step.a+step.b)*.5,y0=(b.h.a+b.h.b)*.5,c0=(c.a+c.b)*.5;
        for(int j=b.L;j<=b.H;j++){
            double pr=b.weights[j-b.L];
            for(int i=i0;i<=i1;i++){
                double l=i*u0-j*y0;
                if(l>=13.)break;
                auto &x=acc[i-i0];
                if(l<=-126.){x[0]+=pr;continue;}
                double t=quick(l),y=t*c0;
                if(y>=235.)break;
                double u=pr*quick(-y);
                x[0]+=u;
                for(int d=1;d<=D;d++){u*=t/d;x[d]+=u;}
            }
        }
        result.assign(H-L+1,Arr<D>{});
        for(int j=a.L;j<=a.H;j++){
            double u=a.weights[j-a.L];
            for(int i=L;i<=H;i++){
                const auto &x=acc[i-j*J-i0];
                auto &y=result[i-L];
                for(int d=0;d<=D;d++)y[d]+=u*x[d];
            }
        }
    }
};
