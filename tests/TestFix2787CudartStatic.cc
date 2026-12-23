extern "C" int hipFree(void *);
int main() { return hipFree(0) == 12345; }
