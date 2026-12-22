// Host code must see the float modf overload without any math header.
float f(float x) { float ip = 0; modf(x, &ip); return ip; }
