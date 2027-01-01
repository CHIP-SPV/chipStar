// A .cpp may have its own max(float, float), and std::max stays constexpr.
#include <algorithm>
inline float max(float a, float b) { return a > b ? a : b; }
using namespace std;
constexpr double c = max(1.0, 2.0);
float f(float x) { return max(x, 1.0f); }
