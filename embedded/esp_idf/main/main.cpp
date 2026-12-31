#include "policy_runner.hpp"
#include <cstdio>

// Boot-time inference check only. Physical outputs remain disconnected.
extern "C" void app_main(void){
    float y[5];
    if(rev8::infer(samples,y))
        printf("%s %.6f %.6f %.6f %.6f %.6f\n",model_id,y[0],y[1],y[2],y[3],y[4]);
}
