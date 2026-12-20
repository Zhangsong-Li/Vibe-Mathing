/* Computation of conditional Gram bounds for equivariant estimators.
   The numerical subspace search supplies arbitrary multipliers. Its accuracy
   does not enter the proof. The two moment bounds are checked independently. */
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <chrono>
namespace est {
using namespace std;
inline void require(bool b,const char *why){if(!b){fprintf(stderr,"verification failed: %s\n",why);exit(2);}}
constexpr int K=5, D=K*(3*K+2), H=610;
struct Frame {
    int n=0;
    double c[H]={},a[H]={};
    double F[K][K]={};  // scalar cross, excluding the constant
    double cross(int j,int i)const{return j==0?c[i]:F[j-1][i];}
        void add(double u,double v){
        require(n<K&&u>=0&&u<=1&&v>0&&v<1,"invalid vector");
        if(u>1.e-13){c[n]=u;a[n]=v;++n;}
    }
    double response()const{double x=0;for(int i=0;i<n;i++)x+=c[i]*c[i];return x;}
};
template<int N>struct Square {
    double y[N][N];
    auto& operator[](int i){return y[i];}
    const auto& operator[](int i)const{return y[i];}
    void reset(int n){
        for(int i=0;i<n;i++)fill_n(y[i],n,0.);
    }
};
using Sq=Square<K>;
using Big=Square<D>;
struct Weights {
    double a[K][H];
    auto& operator[](int i){return a[i];}
    const auto& operator[](int i)const{return a[i];}
};
// Floating point numerical search.
template<int N>
bool cholesky(Square<N>&A,int n) {
    for(int i=0;i<n;i++){
        for(int j=0;j<=i;j++){
            double a=A[i][j];
            for(int k=0;k<j;k++)a-=A[i][k]*A[j][k];
            if(j!=i) A[i][j]=a/A[j][j];
            else if(!(a>1.e-24))return false;
            else A[i][i]=sqrt(a);
        }
    }
    return true;
}
template<int N>
inline void solve(Square<N>&M,double*r,int n){
    for(int i=0;i<n;i++){
        double z=r[i];for(int k=0;k<i;k++)z-=M[i][k]*r[k];r[i]=z/M[i][i];
    }
    for(int i=n;i-->0;){
        r[i]/=M[i][i];
        for(int k=0;k<i;k++)r[k]-=M[i][k]*r[i];
    }
}
inline void jacobi(Sq&A,Sq&V,int n) {
    V.reset(n);for(int i=0;i<n;i++)V[i][i]=1.;
    for(int iter=0;iter<13;iter++){
        bool again=false;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            const double w=A[i][j];
            if(abs(w)<=2.e-17)continue;
            double slope=(A[j][j]-A[i][i])/(2.*w);
            double t=copysign(1./(abs(slope)+sqrt(1.+slope*slope)),slope);
            double c=1./sqrt(1.+t*t),s=t*c;
            for(int k=0;k<n;k++){
                double v=V[i][k],u=V[j][k];
                V[i][k]=c*v-s*u;V[j][k]=s*v+c*u;
                if(k!=i&&k!=j){
                    double a=A[i][k],b=A[j][k];
                    A[k][i]=A[i][k]=c*a-s*b;A[k][j]=A[j][k]=s*a+c*b;
                }
            }
            A[i][i]-=t*w;A[j][j]+=t*w;A[i][j]=A[j][i]=0.;again=true;
        }
        if(!again)break;
    }
}
inline int congr(const Sq&A,const Sq&B,Sq&V,int n) {
    // Modified orthogonalization in A+B, then diagonalize A.
    int m=0;
    Sq F,G,C,R;
    F.reset(n);G.reset(n);
    for(int i=0;i<n;i++){
        double x=A[i][i]+B[i][i];if(!(x>1.e-23))continue;
        fill_n(F[m],n,0.);F[m][i]=1./sqrt(x);
        for(int j=0;j<m;j++){
            double t=G[j][i]*F[m][i];
            for(int k=0;k<i;k++)F[m][k]-=t*F[j][k];
        }
        double v=0.;
        for(int j=0;j<n;j++){
            double t=0.;for(int k=0;k<=i;k++)t+=(A[j][k]+B[j][k])*F[m][k];
            G[m][j]=t;v+=t*F[m][j];
        }
        if(!(v>2.e-10))continue;
        v=1./sqrt(v);for(int j=0;j<n;j++){F[m][j]*=v;G[m][j]*=v;}m++;
    }
    for(int i=0;i<m;i++)for(int j=0;j<=i;j++){
        double s=0.;for(int h=0;h<n;h++){double z=0.;for(int k=0;k<n;k++)z+=A[h][k]*F[i][k];s+=F[j][h]*z;}
        C[i][j]=C[j][i]=s;
    }
    jacobi(C,R,m);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        double s=0.;for(int k=0;k<m;k++)s+=R[i][k]*F[k][j];V[i][j]=s;
    }
    return m;
}
inline double norm1(const double* a,int n){double v=0.;for(int i=0;i<n;i++)v+=abs(a[i]);return v;}
inline double dot(const double*a,const double*b,int n){
    double s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;
}
inline void apply(const Sq&V,Weights&U,int m,int n,int d){
    for(int j=0;j<d;j++){
        double t[K]={};
        for(int k=0;k<n;k++)for(int i=0;i<m;i++)t[i]+=U[k][j]*V[i][k];
        for(int i=0;i<m;i++)U[i][j]=t[i];
    }
}
inline void proj(Sq&C,const Big&A,const Weights&U,int m,int n) {
    for(int i=0;i<m;i++){
        double p[D];for(int k=0;k<n;k++)p[k]=dot(A[k],U[i],n);
        for(int j=0;j<=i;j++)C[i][j]=C[j][i]=dot(p,U[j],n);
    }
}
inline void positive(Sq&F,Sq&G,Sq&E,int n){
    Sq V;jacobi(E,V,n);F.reset(n);G.reset(n);
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        double x=sqrt(abs(E[i][i]))*V[i][j];
        if(E[i][i]>0)F[i][j]=x;else G[i][j]=x;
    }
}
inline double crossnorm(const Sq& F,int i,int j,int n){
    double p=0.;for(int k=0;k<n;k++)p+=F[k][i]*F[k][j];return p;
}
inline double plusrow(const Sq& F,int i,int n){
    double p=0.;for(int k=0;k<n;k++)p+=abs(F[k][i]);return p;
}
