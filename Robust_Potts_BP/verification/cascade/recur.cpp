#include "kernel.hpp"
struct Ker{double a,b;};
struct Integral{
 int q,J,stride;
 I x,delta;
 vector<Ker> pos,neg;
 void setup(int q_,int T){
    q=q_;
    check(4<=q&&q<=10&&10000<=T&&T*(q-1)<100000000,25);
    I t=I(T)/den;
    x=q*t/(1.+t);
    I h=nlog(1.-x);
    J=max(1,int(h.b/.23)+1);
    stride=max(1,int(.23/h.b));
    delta=h/J;
    check(stride<=700&&1<=J&&J<=98&&(stride*delta).a>=.11&&(stride*delta).b<=.23,27);
 }
 Ker ker(int j){
    I l=delta*j;
    if(l.a>=5.5)return {};
    if(l.b<=-126.)return {1.,0.};
    I t=exponential(l);
    I R=exponential(0.-t);
    return {mid(R),mid(R*t)};
 }
 void run(int q_,int T,int S){
    setup(q_,T);
    check(S>=1000000&&S<=152000000,29);
    I mu=I(S)/den*(q-x)/x/x;
    int mode=int(mu.a);
    check(.02<=mu.a&&mu.b<=250000.&&mu.b<=mode+2.,30);
    int w=int(16.*sqrt(mu.b)+155.);
    check((w-2.)*(w-2.)>=up(256.*up(mu.b+(w-2.)/3.))+1.,31);
    int L=max(0,mode-w),H=mode+w;
    check(H-L<17000,32);
    vector<I> p(H-L+1);
    p[mode-L]=1.;
    for(int j=mode-1;j>=L;j--)p[j-L]=(p[j+1-L]*(j+1))/mu;
    for(int j=mode+1;j<=H;j++)p[j-L]=(p[j-1-L]*mu)/j;
    I sum=0.;
    for(I v:p)sum=sum+v;
    vector<double> mass;
    for(I v:p)mass.push_back(mid(v/sum));
    I off=(mode*J)*delta-mu*x;
    I step=stride*delta;
    int low=int((-34.-off.b)/step.a)-1,high=int((34.-off.a)/step.a)+1;
    check((off+low*step).b<=-34.&&(off+high*step).a>=34.&&low>=-600&&high<=600,33);
    int last=high*stride+(mode-L)*J,first=low*stride+(mode-H)*J;
    int start=max(0,int(5.5/delta.a)+2);
    int count=max(0,(int)(126./delta.a)+2);
    double r2=0.,r3=0.;
    // Sparse grid when h is small, avoid evaluating unused kernels.
    double small=1.e-40;
    if (stride>=3){
       pos.reserve(max(last+1,1));neg.reserve(max(1-first,1));
    }
    if(last>=0)pos.resize(last+1,{-1.,0.});
    if(first<0)neg.resize(1-first,{-1.,0.});
    for(int j=low;j<=high;j++){
        I y=off+j*step;
        check(-35.<=y.a&&y.b<=35.,34);
        double a=0.,b=0.;
        for(int i=L;i<=H;i++){
            int k=j*stride+(mode-i)*J;
            double v=mass[i-L];
            if(k>start)continue;
            if(k< -count){a+=v;continue;}
            Ker &u=k>=0?pos[k]:neg[-k];
            if(u.a<0.)u=ker(k);
            a+=v*u.a;b+=v*u.b;
        }
        a+=small;b+=small;
        double v=mid(exponential(0.-y))*q*mid(step);
        double h=v*b*b;
        for(int k=0;k<q-3;k++)h*=a;
        r2+=h*a;
        r3+=q*h*b;
    }
    check(.0<r2&&r2<1.001&&.0<r3&&r3<1.001,35);
    printf("%d %d\n",int(r2*den),int(r3*den));
    fflush(stdout);
 }
};
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    int q,t,s;
    while(scanf("%d%d%d",&q,&t,&s)==3)Integral().run(q,t,s);
}
