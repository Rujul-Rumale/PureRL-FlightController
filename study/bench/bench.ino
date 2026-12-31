// Bench only. No PWM, servo or motor output.
#include <Arduino.h>
#include <SPI.h>
#include <algorithm>
#include "infer.h"
#include "esp_timer.h"
#ifndef BOARD_LABEL
#ifdef FPGA_CS
#define BOARD_LABEL "onboard"
#else
#define BOARD_LABEL "standalone"
#endif
#endif
#ifdef FPGA_CS
#if MODEL_BITS != 8
#error SPI actor requires INT8
#endif
static_assert(sizeof(blob)+D+2*W<=4096,"BRAM overflow");
constexpr int waitBytes=(11*rev8::N+12*rev8::B+31)/8;
constexpr int spiHz=4000000;
uint8_t zeros[waitBytes]={};
void selectActor(){
    SPI.beginTransaction(SPISettings(spiHz,MSBFIRST,SPI_MODE0));
    digitalWrite(FPGA_CS,LOW);
}
void releaseActor(){
    digitalWrite(FPGA_CS,HIGH);
    SPI.endTransaction();
}
bool configure(){
    pinMode(FPGA_CS,OUTPUT);
    digitalWrite(FPGA_CS,HIGH);
    SPI.begin(FPGA_SCK,FPGA_MISO,FPGA_MOSI);
    selectActor();
    SPI.transfer(0x50);
    for(auto v:blob) SPI.transfer(v);
    bool ok=SPI.transfer(0)==0xa5;
    releaseActor();
    return ok;
}
bool fpga(const float *x,float *y,uint32_t &wait){
    selectActor();
    SPI.transfer(0x49);
    for(int j=0;j<D;j++) SPI.transfer(int8_t(lrintf(rev8::limit(x[j],-5,5)*16)));
    int64_t t=esp_timer_get_time();
    SPI.writeBytes(zeros,waitBytes);
    wait=esp_timer_get_time()-t;
    bool ok=SPI.transfer(0)==0xa5;
    for(int j=0;j<5;j++) y[j]=int8_t(SPI.transfer(0))/128.f;
    releaseActor();
    return ok;
}
#endif

constexpr int calls=10000;
static uint32_t elapsed[calls];
static volatile float checksum;
bool benchmark(int mode){
    rev8::Classical controller;
    uint64_t waits=0,total=0;
    int late=0,miss=0;
    for(int i=-256;i<calls;i++){
        const int j=(i+256)%32;
        const float *x=samples+D*j;
        uint32_t wait=0;
        float y[5];
        bool ok=true;
        auto start=esp_timer_get_time();
        if(mode<2) controller.step(mode,x,sensors+4*j,y);
        else if(mode==2) ok=rev8::infer(x,y);
#ifdef FPGA_CS
        else ok=fpga(x,y,wait);
#endif
        uint32_t dt=esp_timer_get_time()-start;
        if(!ok){Serial.println("INFERENCE_ERROR");return false;}
#ifdef FPGA_CS
        if(mode==3 && i<0){
            float expected[5];
            rev8::infer(x,expected);
            for(int k=0;k<5;k++) if(y[k]!=expected[k]){Serial.println("PARITY_ERROR");return false;}
        }
#endif
        checksum+=y[j%5];
        if(i>=0){
            elapsed[i]=dt; total+=dt; waits+=wait;
            late+=dt>10000; miss+=dt>20000;
        }
        if(i%32==0) delay(1);
    }
    std::sort(elapsed,elapsed+calls);
    const char *names[]={"PID","L1_TECS","software","SPI"};
    Serial.printf("%s,%s,%s,%d,%.1f,%u,%u,%u,%u,%d,%d,%.3f,%.3f,%u,%u\n",
        BOARD_LABEL,model_id,names[mode],calls,(elapsed[4999]+elapsed[5000])/2.,
        elapsed[9499],elapsed[9899],elapsed[9999],elapsed[9999]-elapsed[0],late,miss,
        double(waits)/calls,double(total-waits)/calls,ESP.getSketchSize(),
        ESP.getHeapSize()-ESP.getMinFreeHeap());
    return true;
}
void runBench(){
    Serial.println("board,model,mode,n,median_us,p95_us,p99_us,max_us,jitter_pp_us,late10,late20,wait_us,other_us,flash_bytes,peak_heap_bytes");
    for(int i=0;i<3;i++) if(!benchmark(i)) return;
#ifdef FPGA_CS
    if(!configure()){Serial.println("CONFIG_ERROR");return;}
    if(!benchmark(3)) return;
#endif
#ifdef FPGA_CS
    Serial.printf("READY %s spi\n",model_id);
#else
    Serial.printf("READY %s %s\n",model_id,BOARD_LABEL);
#endif
}
void setup(){
    Serial.begin(921600);
    Serial.println("Send BENCH to start");
}
void loop(){
    if(!Serial.available()){delay(1);return;}
    String line=Serial.readStringUntil('\n');
    line.trim();
    if(line=="BENCH"){runBench();return;}
    const char *p=line.c_str();
    float x[D],y[5];
    for(int i=0;i<D;i++){
        char *end;
        x[i]=strtof(p,&end);
        if(end==p||!isfinite(x[i])){Serial.println("ERR");return;}
        p=end;
    }
#ifdef FPGA_CS
    uint32_t wait;
    if(!fpga(x,y,wait)){Serial.println("ERR");return;}
#else
    if(!rev8::infer(x,y)){Serial.println("ERR");return;}
#endif
    for(int i=0;i<5;i++) Serial.printf("%.9g%c",y[i],i==4?'\n':' ');
}
