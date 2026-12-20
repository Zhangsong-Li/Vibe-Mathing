// Product of the two reference count experiments. The per-count values
// at (r step - j h_2) are reused when only the intensities change.
#include "double.hpp"
#include <map>
constexpr int Q=5,M=175;
using Mat=array<array<double,Q>,Q>;
struct E{double m1,m2,m3,a,prod;};
struct Row{double coef;E e[M+1];};
struct Ker{double f[M+1][4];};

struct Mesh{
 int m,h,high,layers;
 int num[M+1],denom[M+1],code[32*M+1];
 I B,A[M+1],cc,X,Y;
 vector<Row> mesh;
 map<pair<int,int>,vector<double>> table;
 double c[M+1],s0;
 void setup(int m_,int l_,int b,int C,int ay,int by){
    h=m_;layers=l_;
    check(4<=h&&h<=32&&1<=layers&&layers<=5&&0<ay&&ay<by,24);
    high=h/2;
    int L=(1<<layers)*h;
    m=-1;
    fill(code,code+L+1,-1);
    for(int u=0;u<=layers;u++){
        int t=1<<u;
        // first (small) coordinates and the distinguished maximum
        for(int j=0;j<=h*t;j++)if(j<=2*high||j>=h*t-2*high||u==0){
            int a=j*(L/(h*t));
            if(code[a]>=0)continue;
            check(m+1<=M,25);num[++m]=a;denom[m]=L;code[a]=m;
        }
    }
    check(30000000<=b&&b<=88000000&&30000000<=C&&C<=97500000,26);
    B=I(b)/den;cc=I(C)/den;
    X=q*B/(q-1.+B);
    Y=X*ay/by;
    s0=mid(cc);
    for(int i=0;i<=m;i++){
        A[i]=1.+B/(q-1.)*(1.-I(q*num[i])/denom[i]);
        check(A[i].a>.119&&A[i].b<1.221&&A[i].b<up(A[i].a*(1.+1.e-12)),27);
        c[i]=mid(A[i]);
    }
    table.clear();
 }
 const vector<double>& kernel(int r,int j,double x,double y){
    auto item=table.try_emplace({r,j});
    auto &out=item.first->second;
    if(!item.second)return out;
    double l=r*x-j*y;
    if(l<=-126.||l>=12.)return out;
    double t=quick(l);
    out.resize(4*(m+1));
    for(int i=0;i<=m;i++){
        double u=t*c[i],v=s0*u,w=u*(1.-s0);
        if(w>=230.)continue;
        double R=u>=230.?0.:quick(-u);
        out[4*i]=R;out[4*i+1]=t*R;out[4*i+2]=t*t*R;
        double a=s0*c[i];
        if(v>=.5){
            double d=v>=230.?0.:quick(-v);
            out[4*i+3]=2.*quick(-w)*(1.-(1.+v)*d)/(a*a);
        }else{
            double b=1.;
            for(int k=19;k>=3;k--)b=1.+b*v/k;
            out[4*i+3]=b*t*t*R;
        }
    }
    return out;
 }
 void weights(int U,int V){
    check(0<=U&&0<=V&&U+V<=240000000,28);
    Mesh2 g;
    g.a.fromx(X,U);g.b.fromx(Y,V);
    g.grid(.38,36.);
    auto &a=g.a;auto &b=g.b;
    int low=g.L-a.H*g.J,high=g.H-a.L*g.J;
    double width=max(abs(low),abs(high))*(g.step.b-g.step.a)+b.H*(b.h.b-b.h.a);
    check(width<=3.e-11,29);
    double x=mid(g.step),y=mid(b.h);
    int n=4*(m+1),stride=high-low+1;
    vector<double> acc(n*stride);
    for(int j=b.L;j<=b.H;j++){
        double pr=b.weights[j-b.L];
        for(int r=low;r<=high;r++){
            auto *p=&acc[n*(r-low)];
            double l=r*x-j*y;
            if(l>=12.)break;
            if(l<=-126.){for(int i=0;i<n;i+=4)p[i]+=pr;continue;}
            auto &u=kernel(r,j,x,y);
            check(int(u.size())==n,30);
            for(int i=0;i<n;i++)p[i]+=pr*u[i];
        }
    }
    int nr=g.H-g.L+1;
    vector<double> sum(n*nr);
    for(int j=a.L;j<=a.H;j++){
        double pr=a.weights[j-a.L];
        auto *p=&acc[n*(g.L-j*g.J-low)];
        for(int i=0;i<nr*n;i++)sum[i]+=pr*p[i];
    }
    mesh.clear();mesh.reserve(nr);
    for(int i=0;i<nr;i++){
        Row row{};
        row.coef=.5*q*g.w[i];
        for(int j=0;j<=m;j++){
            auto *p=&sum[n*i+4*j];
            double v=p[0]+1.e-40,l=(p[1]+1.e-40)/v,r=(p[2]+1.e-40)/v,w=(p[3]+1.e-40)/v;
            check(9.e-41<=v&&v<1.001&&l>0.&&r>0.&&w>0.&&l<170000.&&r<3.e10&&w<1.e44&&l*v<4.&&r*v<40.&&w*v<2000.,31);
            row.e[j]={l,r,w,c[j],v};
        }
        mesh.push_back(row);
    }
 }
 double top=0.,worst=0.;
 int count=0;
 int z[Q];
 // Check a proposed generalized eigenvalue with outward-rounded Schur complements.
 bool accept(const Mat &X,const double*d,double eps,double val){
    I R[Q][Q];
    int k=q-1;
    for(int i=0;i<k;i++)for(int j=i;j<k;j++)
        R[i][j]=I(val)*d[k]-eps+I(X[i][k])+X[j][k]-X[i][j]-X[k][k]+(i==j?I(val)*d[i]-eps:I(0.));
    for(int i=0;i<k;i++){
        if(R[i][i].a<=1.e-12)return false;
        for(int j=i+1;j<k;j++)for(int l=j;l<k;l++)R[j][l]=R[j][l]-R[i][j]*R[i][l]/R[i][i];
    }
    return true;
 }
 void calc(double c){
    Mat X{};
    double err=0.;
    for(const Row &row:mesh){
        double P=row.coef,C=0.,G=0.,F=0.,S=0.,R=0.,T=0.,L=0.,Gw=0.,Tv=0.;
        double u[Q],v[Q],w[Q],a[Q],B[Q],D[Q];
        for(int i=0;i<q;i++){
            E e=row.e[z[i]];
            u[i]=e.m1;v[i]=e.m2;w[i]=e.m3;a[i]=e.a;
            double t=a[i]*u[i];
            P*=e.prod;
            C+=t;F+=t*t;
            B[i]=a[i]*w[i];Gw+=a[i]*B[i];G+=a[i]*a[i]*v[i];
            D[i]=a[i]*v[i]-t*u[i];
            S+=B[i];R+=t*u[i]+a[i]*v[i];T+=w[i];L+=u[i];Tv+=v[i];
        }
        double H=G-F+C*C;
        for(int i=0;i<q;i++){
            X[i][i]+=P*(w[i]*H+v[i]*Gw-2.*B[i]*(C*u[i]+D[i]));
            for(int j=i+1;j<q;j++){
                X[i][j]+=P*(Gw*u[i]*u[j]-C*(B[i]*u[j]+B[j]*u[i])-B[i]*D[j]-B[j]*D[i]);
            }
        }
        err+=P*((G+F+C*C)*T+Gw*Tv+2.*S*(C*L+R)+Gw*L*L);
    }
    double eps=err*7.e-7+5.e-7;
    check(eps>0.&&eps<.1&&isfinite(eps),37);
    worst=max(worst,eps);
    double d[Q];
    I t=q*B/(q-1.+B);
    int n=active,k=num[z[0]]/((h<<layers)/n);
    check(num[z[0]]%((h<<layers)/n)==0,45);
    I u=t/(n-t*min(n,1+k));
    I factor=1.+(3.+u)*u*u/4.;
    for(int i=0;i<q;i++){
        int l=num[z[i]]/((h<<layers)/n);
        check(num[z[i]]%((h<<layers)/n)==0&&0<=l&&l<=k,47);
        I e=cc/(n-cc*min(n,l+1));
        d[i]=(1./(1.-cc*l/n)/(1.+e*e/4.)/factor).a;
        for(int h=i;h<q;h++)check(abs(X[i][h])<1.e3,38);
    }
    count++;
    // Update global upper bound by certified bisection.
    if(top>0.&&accept(X,d,eps,top))return;
    double l=top,r=10.;
    for(int k=0;k<18;k++){
        double s=(l+r)*.5;
        if(accept(X,d,eps,s))r=s;else l=s;
    }
    check(accept(X,d,eps,r),39);
    top=r;
 }
 int active;
 void all(int i,int n,int largest,double c){
    if(i==q){if(n==0)calc(c);return;}
    for(int j=min(n,largest);j>=0&&j*(q-i)>=n;j--){
        z[i]=code[j*((h<<layers)/active)];check(0<=z[i]&&z[i]<=m,46);
        all(i+1,n-j,j,c);
    }
 }
 int run(int u,int v){
    weights(u,v);
    top=worst=0.;count=0;
    active=h;
    all(0,h,h-high,0.);
    for(int a=1;a<=layers;a++){
        active=h<<a;
        int end=(a==layers?active:active-high);
        for(int j=active-2*high;j<=end;j++){
            z[0]=code[j<<(layers-a)];check(0<=z[0]&&z[0]<=m,48);
            all(1,active-j,j,0.);
        }
    }
    check(count>0&&top>0.,41);
    return int(up(top*den/(1.-1.e-5)))+3;
 }
};
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    Mesh z;
    array<int,6> p{},last{};
    int u,v;
    while(scanf("%d%d%d%d%d%d%d%d",&p[0],&p[1],&p[2],&p[3],&p[4],&p[5],&u,&v)==8){
        if(last!=p){z.setup(p[0],p[1],p[2],p[3],p[4],p[5]);last=p;}
        int val=z.run(u,v);
        printf("%d %d %.9g %zu\n",val,z.count,z.worst,z.table.size());fflush(stdout);
    }
}
