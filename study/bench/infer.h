#pragma once
#include "model.h"
#include <math.h>
#include <stdint.h>
namespace rev8 {
constexpr int N=W*(D+W+5), B=2*W+5;
inline float limit(float x,float lo=-1,float hi=1){return fminf(hi,fmaxf(lo,x));}
inline bool infer(const float *obs,float *out){
    for(int j=0;j<D;j++) if(!isfinite(obs[j])) return false;
#if MODEL_BITS==32
    using Acc=float;
#else
    using Acc=int64_t;
#endif
    Acc a[2][D>W?D:W];
    for(int j=0;j<D;j++){
#if MODEL_BITS==32
        a[0][j]=obs[j];
#else
        a[0][j]=lrintf(limit(obs[j],-5,5)*(MODEL_BITS==8?16:4096));
#endif
    }
    int k=0,b=0;
    for(int l=0;l<3;l++){
        for(int i=0;i<(l==2?5:W);i++,b++){
#if MODEL_BITS==8
            uint32_t raw=0;
            for(int t=0;t<4;t++) raw=(raw<<8)|blob[N+4*b+t];
            Acc sum=int32_t(raw);
            for(int j=0;j<(l?W:D);j++) sum+=a[l%2][j]*int8_t(blob[k++]);
#else
            Acc sum=biases[b];
            for(int j=0;j<(l?W:D);j++) sum+=a[l%2][j]*weights[k++];
#endif
#if MODEL_BITS==32
            if(l==2) out[i]=limit(sum);
            else a[1-l%2][i]=tanhf(sum);
#else
            int sign=sum<0?-1:1, s=shifts[l];
            Acc mag=sum*sign;
            if(s) mag=(mag+(Acc(1)<<(s-1)))>>s;
#if MODEL_BITS==8
            if(l==2) out[i]=sign*(mag>127?127:mag)/128.f;
            else a[1-l%2][i]=sign*blob[N+4*B+(mag>128?128:mag)];
#else
            if(l==2) out[i]=sign*(mag>32767?32767:mag)/32768.f;
            else a[1-l%2][i]=sign*lut[mag>4096?4096:mag];
#endif
#endif
        }
    }
    return true;
}

struct Classical {
    float a=0,b=0;
    void step(bool l1,const float *x,const float *aux,float *out){
        const float pi=3.14159265f,g=9.80665f;
        float roll=atan2f(x[0],x[1]), pitch=atan2f(x[2],x[3]);
        float speed=aux[0],ias=aux[1],climb=aux[2],ay=aux[3];
        float course=atan2f(x[14],x[15]), ct=10*x[18],curv=x[19]/45;
        float bank=roll+x[16]*pi/2,err=-x[8],ref=x[40];
        if(x[26]>.5f||x[29]>.5f){
            if(l1){
                float v=fmaxf(4,speed),dist=fmaxf(18,8.25f*v/pi);
                float k=.7f*curv+.3f*(x[31]+x[34]+x[37])/135;
                float eta=limit(course+asinf(limit(-ct/dist+.5f*dist*k,-.95f,.95f)),-1.45f,1.45f);
                bank=atanf(2*v*v*sinf(eta)/(dist*g));
            } else bank=atanf(speed*speed*curv/9.81f)+1.25f*course-.017f*ct;
        }
        bank=limit(bank,-.44f,.44f);
        float target=.045946707f, power=.65274269f;
        if(x[27]<=.5f){
            target=limit(pitch+x[17]*pi/4,-.25f,.25f);
            power+=.45f*err;
        } else if(l1){
            float v=fmaxf(6,ias),under=limit((9.75f-ias)/1.5f,0,1);
            float gamma=limit(limit(ref+1.1f*x[10],-1.25f,.75f)/v,-.18f,.14f)-limit(climb/v,-.35f,.35f);
            float vel=1.5f*(1+1.8f*under)*err/fmaxf(8,v+err);
            a=limit(a+.02f*(gamma+vel),-.35f,.35f);
            b=limit(b+.02f*(gamma-vel),-.25f,.25f);
            power+=2.8f*(gamma+vel)+.65f*a+.42f*bank*bank+.5f*under;
            target+=limit(1.35f*(gamma-vel)+.28f*b+.2f*roll*roll,-.22f,.20f);
        } else {
            a=limit(a+.00032f*(ref-climb),-.16f,.16f);
            b=limit(b+.001f*err,-.3f,.3f);
            target+=limit(.065f*ref+.032f*(ref-climb)+a+.23f*roll*roll,-.2f,.2f);
            power+=.35f*ref+.45f*err+.42f*bank*bank+b;
        }
        out[0]=limit((l1?1.6f:1.5f)*(bank-roll)-(l1?.28f:.27f)*x[4]*pi);
        out[1]=limit(-.65217604f+(l1?2.1f:2.f)*(pitch-target)+(l1?.42f:.4f)*x[5]*pi);
        out[2]=limit(l1?.24f*x[6]*pi+.04f*ay/g:.18f*x[6]*pi);
        out[3]=limit(power);
        out[4]=0;
    }
};
}
