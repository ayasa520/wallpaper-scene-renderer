#include "passes/box.h"

void main() {
    gl_FragColor = vec4(pow(vividBoxMean().rgb, CAST3(1.0 / 2.2)), 1.0);
}
