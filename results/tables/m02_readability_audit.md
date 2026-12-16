# Stage 2 Readability & Anti-Obfuscation Audit

- **Accepted Programs Total**: 2019
- **Audit Sample Size**: 30 (requested up to 30)
- **Readability Gate Enforced**: True
- **Rejected After Eval Pass**: 2
- **Mean LOC (Orig -> Cand)**: 21.16 -> 17.89
- **Mean Max Line Length (Orig -> Cand)**: 45.73 -> 44.62
- **Mean Identifier Length (Orig -> Cand)**: 2.99 -> 3.22
- **Mean Max Brace Nesting (Orig -> Cand)**: 2.55 -> 2.45

## 1. `codenet:train:p02570:s840760550` (codenet)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `4`, cand `1`)
- **Sizes**: `-O0` 94 -> 86 B, `-Oz` 93 -> 93 B, gap 1 -> -7 B (`rel_reduction=8.0000`)
- **Readability**: LOC 9 -> 7, max_line 32 -> 38, avg_ident 2.31 -> 2.00, nesting 1 -> 1

### Original (`P`)

```c
#include <stdio.h>
int main(void){
    
    int d, s, t;
    scanf("%d%d%d", &d, &t, &s);
    if (d <= t * s)
        printf("Yes");
    else 
        printf("No");
    
    
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>
int main(void){
    int d, t, s;
    scanf("%d%d%d", &d, &t, &s);
    printf(d <= t * s ? "Yes" : "No");
    return 0;
}
```

## 2. `codenet:train:p02570:s782040944` (codenet)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 94 -> 79 B, `-Oz` 93 -> 93 B, gap 1 -> -14 B (`rel_reduction=15.0000`)
- **Readability**: LOC 10 -> 7, max_line 33 -> 38, avg_ident 2.43 -> 2.00, nesting 1 -> 1

### Original (`P`)

```c
#include <stdio.h>

int main()
{
	int a,b,c,time;
  	scanf("%d %d %d", &a, &b, &c);
  
  	if (a <=  b * c)
      printf("Yes");
  	else
      printf("No");
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main()
{
    int a, b, c;
    scanf("%d %d %d", &a, &b, &c);
    printf(a <= b * c ? "Yes" : "No");
}
```

## 3. `codenet:train:p02576:s457760467` (codenet)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 92 -> 82 B, `-Oz` 91 -> 91 B, gap 1 -> -9 B (`rel_reduction=10.0000`)
- **Readability**: LOC 13 -> 8, max_line 46 -> 37, avg_ident 1.96 -> 1.92, nesting 1 -> 1

### Original (`P`)

```c
#include <stdio.h>
typedef long long ll;
#define rep(i,n) for(int i=0; i<(int)(n); i++)

int main()
{
   int N,X,T;
   scanf("%d%d%d", &N,&X,&T);

   int ans;
   ans=(N+X-1)/X;
   ans=ans*T;

   printf("%d", ans);

   return 0;
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main()
{
   int N, X, T;
   scanf("%d%d%d", &N, &X, &T);

   printf("%d", (N + X - 1) / X * T);

   return 0;
}
```

## 4. `exebench:train_real_simple_io:0001828` (exebench)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `3`, cand `0`)
- **Sizes**: `-O0` 106 -> 11 B, `-Oz` 4 -> 4 B, gap 102 -> 7 B (`rel_reduction=0.9314`)
- **Readability**: LOC 9 -> 4, max_line 19 -> 19, avg_ident 1.92 -> 13.00, nesting 1 -> 1

### Original (`P`)

```c
int debug_step_02()
{
 int x = 1;
 x++;
 x++;x++;
 x++;x++;x++;
 x++;x++;x++;x++;
 return x;
}
```

### Rewritten (`P'`)

```c
int debug_step_02()
{
    return 11;
}
```

## 5. `exebench:train_real_simple_io:0001834` (exebench)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 1460 -> 977 B, `-Oz` 913 -> 913 B, gap 547 -> 64 B (`rel_reduction=0.8830`)
- **Readability**: LOC 123 -> 23, max_line 45 -> 94, avg_ident 6.99 -> 6.99, nesting 2 -> 2

### Original (`P`)

```c
int check(char *typechar) {
 if(strstr(typechar, ".avi")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".flv")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".mkv")!=NULL) {
  return 1;;
 }
 else if(strstr(typechar, ".3gp")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".mpg")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".mpeg")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".mp4")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".jpeg")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".npg")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".tif")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".gif")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".flv")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".bmp")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".png")!=NULL) {
  return 1;
 }
 else if(strstr(typechar, ".tar")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".tar.gz")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".zip")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".rar")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".7zip")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".iso")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".tar")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".gz2")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".bz")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".gz")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".rz")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".cab")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".car")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, ".jar")!=NULL) {
  return 2;
 }
 else if(strstr(typechar, "a.out")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".o")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".COFF")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".pdf")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".odp")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".docx")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".c")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".cpp")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".rtf")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".doc")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".pptx")!=NULL) {
  return 3;
 }
 else if(strstr(typechar, ".ppt")!=NULL) {
  return 3;
 }
 return 0;
}
```

### Rewritten (`P'`)

```c
int check(char *typechar) {
    if (strstr(typechar, ".avi") || strstr(typechar, ".flv") || strstr(typechar, ".mkv") ||
        strstr(typechar, ".3gp") || strstr(typechar, ".mpg") || strstr(typechar, ".mpeg") ||
        strstr(typechar, ".mp4") || strstr(typechar, ".jpeg") || strstr(typechar, ".npg") ||
        strstr(typechar, ".tif") || strstr(typechar, ".gif") || strstr(typechar, ".bmp") ||
        strstr(typechar, ".png")) {
        return 1;
    }
    if (strstr(typechar, ".tar") || strstr(typechar, ".tar.gz") || strstr(typechar, ".zip") ||
        strstr(typechar, ".rar") || strstr(typechar, ".7zip") || strstr(typechar, ".iso") ||
        strstr(typechar, ".gz2") || strstr(typechar, ".bz") || strstr(typechar, ".gz") ||
        strstr(typechar, ".rz") || strstr(typechar, ".cab") || strstr(typechar, ".car") ||
        strstr(typechar, ".jar")) {
        return 2;
    }
    if (strstr(typechar, "a.out") || strstr(typechar, ".o") || strstr(typechar, ".COFF") ||
        strstr(typechar, ".pdf") || strstr(typechar, ".odp") || strstr(typechar, ".docx") ||
        strstr(typechar, ".c") || strstr(typechar, ".cpp") || strstr(typechar, ".rtf") ||
        strstr(typechar, ".doc") || strstr(typechar, ".pptx") || strstr(typechar, ".ppt")) {
        return 3;
    }
    return 0;
}
```

## 6. `exebench:train_real_simple_io:0002284` (exebench)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 44 -> 28 B, `-Oz` 15 -> 15 B, gap 29 -> 13 B (`rel_reduction=0.5517`)
- **Readability**: LOC 7 -> 4, max_line 57 -> 57, avg_ident 4.12 -> 5.25, nesting 1 -> 1

### Original (`P`)

```c
static inline unsigned long find_zero(unsigned long mask)
{
 unsigned long ret;






 ret = (0x0ff0001 + mask) >> 23;

 ret &= mask;


 return ret;
}
```

### Rewritten (`P'`)

```c
static inline unsigned long find_zero(unsigned long mask)
{
    return ((0x0ff0001 + mask) >> 23) & mask;
}
```

## 7. `codenet:train:p02570:s382162056` (codenet)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `2`, cand `0`)
- **Sizes**: `-O0` 93 -> 84 B, `-Oz` 91 -> 91 B, gap 2 -> -7 B (`rel_reduction=4.5000`)
- **Readability**: LOC 11 -> 7, max_line 28 -> 31, avg_ident 2.31 -> 1.83, nesting 2 -> 1

### Original (`P`)

```c
#include <stdio.h>

int main(void){
	int D,T,S;
	scanf("%d %d %d",&D,&T,&S);
	if(D <= T*S){
		printf("Yes\n");
	}else{
		printf("No\n");
	}
	return 0;
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main(void){
	int D,T,S;
	scanf("%d %d %d",&D,&T,&S);
	puts(D <= T*S ? "Yes" : "No");
	return 0;
}
```

## 8. `codenet:train:p02576:s297267858` (codenet)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 92 -> 86 B, `-Oz` 91 -> 91 B, gap 1 -> -5 B (`rel_reduction=6.0000`)
- **Readability**: LOC 11 -> 8, max_line 31 -> 34, avg_ident 2.39 -> 2.33, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>
#include <math.h>

typedef long long ll;

int main() {
	int n, x, t;
	scanf("%d %d %d", &n, &x, &t);
	
	int times = (n + x - 1) / x;
	int ans = t * times;
	printf("%d", ans);
	
	
	return 0;
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main() {
    int n, x, t;
    scanf("%d %d %d", &n, &x, &t);

    int times = (n + x - 1) / x;
    printf("%d", t * times);

    return 0;
}
```

## 9. `codenet:train:p02576:s580722720` (codenet)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 102 -> 90 B, `-Oz` 99 -> 99 B, gap 3 -> -9 B (`rel_reduction=4.0000`)
- **Readability**: LOC 10 -> 8, max_line 34 -> 53, avg_ident 1.79 -> 2.15, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>
#include<math.h>
int main(){
  int n, x, t, a, b;
  scanf("%d %d %d ",&n, &x, &t);
 
  a = ceil((double)n / (double)x);
  b = a * t;
  printf("%d",b);
  return (0);
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>
#include<math.h>
int main(){
  int n, x, t;
  scanf("%d %d %d ",&n, &x, &t);

  printf("%d", (int)ceil((double)n / (double)x) * t);
  return 0;
}
```

## 10. `exebench:train_real_simple_io:0002840` (exebench)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `2`, cand `1`)
- **Sizes**: `-O0` 77 -> 13 B, `-Oz` 8 -> 8 B, gap 69 -> 5 B (`rel_reduction=0.9275`)
- **Readability**: LOC 17 -> 9, max_line 42 -> 44, avg_ident 9.50 -> 9.00, nesting 2 -> 2

### Original (`P`)

```c
char *
GetBitSize()
{
    size_t pointerSize = sizeof(intptr_t);
    if (4 == pointerSize)
    {
        return "32-bits";
    }
    else if (8 == pointerSize)
    {
        return "64-bits";
    }
    else
    {
        return "Non-standard bits";
    }
}
```

### Rewritten (`P'`)

```c
char *
GetBitSize()
{
    switch (sizeof(intptr_t)) {
        case 4: return "32-bits";
        case 8: return "64-bits";
        default: return "Non-standard bits";
    }
}
```

## 11. `exebench:train_real_simple_io:0002527` (exebench)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `2`)
- **Sizes**: `-O0` 148 -> 54 B, `-Oz` 37 -> 31 B, gap 111 -> 23 B (`rel_reduction=0.7928`)
- **Readability**: LOC 5 -> 19, max_line 364 -> 49, avg_ident 15.50 -> 17.33, nesting 1 -> 2

### Original (`P`)

```c
int
         Expressions_IsAssignOp(int Expressions_sym)
         {
          return (((Expressions_sym == 31)) || ((Expressions_sym == 76)) || ((Expressions_sym == 77)) || ((Expressions_sym == 78)) || ((Expressions_sym == 79)) || ((Expressions_sym == 75)) || ((Expressions_sym == 80)) || ((Expressions_sym == 81)) || ((Expressions_sym == 82)) || ((Expressions_sym == 83)) || ((Expressions_sym == 84)) || ((Expressions_sym == 85)));
         }
```

### Rewritten (`P'`)

```c
int Expressions_IsAssignOp(int Expressions_sym) {
    switch (Expressions_sym) {
        case 31:
        case 75:
        case 76:
        case 77:
        case 78:
        case 79:
        case 80:
        case 81:
        case 82:
        case 83:
        case 84:
        case 85:
            return 1;
        default:
            return 0;
    }
}
```

## 12. `exebench:train_real_simple_io:0001170` (exebench)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `1`)
- **Sizes**: `-O0` 330 -> 216 B, `-Oz` 101 -> 97 B, gap 229 -> 119 B (`rel_reduction=0.4803`)
- **Readability**: LOC 27 -> 22, max_line 48 -> 52, avg_ident 2.74 -> 3.03, nesting 3 -> 3

### Original (`P`)

```c
int htoi2(char s[]) {
    int i = 0;
    int inHex = 1;
    int result = 0;
    int hexdigit;

    if (s[i] == '0') {
        ++i;
        if (s[i] == 'x' || s[i] == 'X') {
            ++i;
        }
    }

    for (; inHex == 1; i++) {
        if (s[i] >= '0' && s[i] <= '9') {
            hexdigit = s[i] - '0';
        } else if (s[i] >= 'a' && s[i] <= 'f') {
            hexdigit = 10 + s[i] - 'a' ;
        } else if (s[i] >= 'A' && s[i] <= 'F') {
            hexdigit = 10 + s[i] - 'A' ;
        } else {
            inHex = 0;
        }

        if (inHex == 1) {
            result = 16 * result + hexdigit;
        }
    }
    return result;
}
```

### Rewritten (`P'`)

```c
int htoi2(char s[]) {
    int i = 0;
    int result = 0;
    int hexdigit;

    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        i = 2;

    while (1) {
        char c = s[i];
        if (c >= '0' && c <= '9') {
            hexdigit = c - '0';
        } else if (c >= 'a' && c <= 'f') {
            hexdigit = 10 + c - 'a';
        } else if (c >= 'A' && c <= 'F') {
            hexdigit = 10 + c - 'A';
        } else {
            break;
        }
        result = 16 * result + hexdigit;
        i++;
    }
    return result;
}
```

## 13. `codenet:train:p02570:s446872138` (codenet)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `2`, cand `0`)
- **Sizes**: `-O0` 93 -> 84 B, `-Oz` 91 -> 91 B, gap 2 -> -7 B (`rel_reduction=4.5000`)
- **Readability**: LOC 8 -> 7, max_line 27 -> 26, avg_ident 2.31 -> 1.83, nesting 1 -> 1

### Original (`P`)

```c
#include <stdio.h>
int main(){
	int d,t,s;
	scanf("%d%d%d",&d,&t,&s);
	if(d<=s*t)printf("Yes\n");
	else printf("No\n");
	return 0;
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>
int main(){
	int d,t,s;
	scanf("%d%d%d",&d,&t,&s);
	puts(d<=s*t?"Yes":"No");
	return 0;
}
```

## 14. `codenet:train:p02570:s227659759` (codenet)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 98 -> 79 B, `-Oz` 93 -> 93 B, gap 5 -> -14 B (`rel_reduction=3.8000`)
- **Readability**: LOC 13 -> 6, max_line 29 -> 38, avg_ident 2.62 -> 2.00, nesting 2 -> 1

### Original (`P`)

```c
#include<stdio.h>
int main()
{
  int d,t,s,dist;
  scanf("%d %d %d",&d,&t,&s);
  dist=s*t;
  if(d<=dist)
  {
    printf("Yes");
  }
  else
    printf("No");
  
  
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main() {
    int d, t, s;
    scanf("%d %d %d", &d, &t, &s);
    printf(d <= s * t ? "Yes" : "No");
}
```

## 15. `codenet:train:p02570:s197989917` (codenet)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 93 -> 89 B, `-Oz` 91 -> 91 B, gap 2 -> -2 B (`rel_reduction=2.0000`)
- **Readability**: LOC 9 -> 11, max_line 28 -> 28, avg_ident 2.21 -> 2.00, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>
int main(void)
{
	int d,t,s,x;
	scanf("%d %d %d",&d,&t,&s);
	if(d<=s*t)	printf("Yes\n");
	else printf("No\n");
	return 0;
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>
int main(void)
{
	int d,t,s;
	scanf("%d %d %d",&d,&t,&s);
	if(d <= s * t)
		puts("Yes");
	else
		puts("No");
	return 0;
}
```

## 16. `exebench:train_real_simple_io:0001246` (exebench)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `4`, cand `1`)
- **Sizes**: `-O0` 327 -> 75 B, `-Oz` 36 -> 32 B, gap 291 -> 43 B (`rel_reduction=0.8522`)
- **Readability**: LOC 13 -> 9, max_line 44 -> 39, avg_ident 1.16 -> 1.78, nesting 1 -> 3

### Original (`P`)

```c
int isFPLsbs ( int i )
{
   int q;
   q = 0; if (i == q || i == q+1) return 1;
   q = 10; if (i == q || i == q+1) return 1;
   q = 20; if (i == q || i == q+1) return 1;
   q = 30; if (i == q || i == q+1) return 1;
   q = 40; if (i == q || i == q+1) return 1;
   q = 50; if (i == q || i == q+1) return 1;
   q = 60; if (i == q || i == q+1) return 1;
   q = 70; if (i == q || i == q+1) return 1;
   return 0;
}
```

### Rewritten (`P'`)

```c
int isFPLsbs(int i)
{
    for (int q = 0; q <= 70; q += 10) {
        if (i == q || i == q + 1) {
            return 1;
        }
    }
    return 0;
}
```

## 17. `exebench:train_real_simple_io:0004020` (exebench)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 159 -> 47 B, `-Oz` 14 -> 14 B, gap 145 -> 33 B (`rel_reduction=0.7724`)
- **Readability**: LOC 5 -> 4, max_line 69 -> 30, avg_ident 1.33 -> 2.00, nesting 1 -> 1

### Original (`P`)

```c
static int isNum(char c)
{

  return (c == '0' || c == '1' || c == '2' || c == '3' || c == '4' ||
   c == '5' || c == '6' || c == '7' || c == '8' || c == '9');
}
```

### Rewritten (`P'`)

```c
static int isNum(char c)
{
  return c >= '0' && c <= '9';
}
```

## 18. `exebench:train_real_simple_io:0000753` (exebench)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 84 -> 52 B, `-Oz` 13 -> 13 B, gap 71 -> 39 B (`rel_reduction=0.4507`)
- **Readability**: LOC 3 -> 6, max_line 40 -> 35, avg_ident 1.50 -> 2.27, nesting 1 -> 1

### Original (`P`)

```c
int minthree(int a, int b, int c) {
 return ((((a<b)?a:b)<c)?((a<b)?a:b):c);
}
```

### Rewritten (`P'`)

```c
int minthree(int a, int b, int c) {
    int min = a;
    if (b < min) min = b;
    if (c < min) min = c;
    return min;
}
```

## 19. `codenet:train:p02570:s451435459` (codenet)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `3`, cand `0`)
- **Sizes**: `-O0` 93 -> 84 B, `-Oz` 91 -> 91 B, gap 2 -> -7 B (`rel_reduction=4.5000`)
- **Readability**: LOC 10 -> 7, max_line 34 -> 35, avg_ident 1.95 -> 1.83, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>
#define max(a,b) ((a)>(b)?(a):(b))
typedef long long int ll;
int main() {
    int r,c,k;
    scanf("%d %d %d",&r,&c,&k);
    if (r>c*k) printf("No\n");
    else printf("Yes\n");
    return 0;
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>
int main() {
    int r, c, k;
    scanf("%d %d %d", &r, &c, &k);
    puts(r > c * k ? "No" : "Yes");
    return 0;
}
```

## 20. `codenet:train:p02570:s882044781` (codenet)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 110 -> 97 B, `-Oz` 106 -> 106 B, gap 4 -> -9 B (`rel_reduction=3.2500`)
- **Readability**: LOC 13 -> 7, max_line 30 -> 46, avg_ident 2.67 -> 2.00, nesting 2 -> 1

### Original (`P`)

```c
#include<stdio.h>

int main(){
  int d,t,s;
  scanf("%d %d %d", &d,&t,&s);
  double speed = (double)d/t;
  if(s>=speed){
    printf("Yes");
  }
  else{
    printf("No");
  }
  return 0;
}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main() {
    int d, t, s;
    scanf("%d %d %d", &d, &t, &s);
    printf(s >= (double)d / t ? "Yes" : "No");
    return 0;
}
```

## 21. `codenet:train:p02570:s444042125` (codenet)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 93 -> 89 B, `-Oz` 91 -> 91 B, gap 2 -> -2 B (`rel_reduction=2.0000`)
- **Readability**: LOC 11 -> 11, max_line 34 -> 34, avg_ident 2.31 -> 2.00, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>

int main(void)
{
    int D, T, S;

    scanf("%d %d %d", &D, &T, &S);
    if(D <= T*S)
        printf("Yes\n");
    else
        printf("No\n");

    return 0;
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>

int main(void)
{
    int D, T, S;

    scanf("%d %d %d", &D, &T, &S);
    if(D <= T*S)
        puts("Yes");
    else
        puts("No");

    return 0;
}
```

## 22. `exebench:train_real_simple_io:0000829` (exebench)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `1`, cand `0`)
- **Sizes**: `-O0` 51 -> 11 B, `-Oz` 4 -> 4 B, gap 47 -> 7 B (`rel_reduction=0.8511`)
- **Readability**: LOC 7 -> 3, max_line 15 -> 15, avg_ident 1.67 -> 3.00, nesting 2 -> 1

### Original (`P`)

```c
int bar(void) {
 int i = 0;
 do {
  if (i++)
   return 1;
 } while (1);
}
```

### Rewritten (`P'`)

```c
int bar(void) {
    return 1;
}
```

## 23. `exebench:train_real_simple_io:0001339` (exebench)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 34 -> 11 B, `-Oz` 4 -> 4 B, gap 30 -> 7 B (`rel_reduction=0.7667`)
- **Readability**: LOC 7 -> 4, max_line 33 -> 33, avg_ident 5.80 -> 9.00, nesting 1 -> 1

### Original (`P`)

```c
static inline int vis_level(void)
{
    int accel = 0;
    accel |= 1;
    accel |= 2;
    return accel;
}
```

### Rewritten (`P'`)

```c
static inline int vis_level(void)
{
    return 3;
}
```

## 24. `exebench:train_real_simple_io:0001750` (exebench)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 54 -> 34 B, `-Oz` 29 -> 20 B, gap 25 -> 14 B (`rel_reduction=0.4400`)
- **Readability**: LOC 4 -> 4, max_line 31 -> 31, avg_ident 2.80 -> 2.80, nesting 1 -> 1

### Original (`P`)

```c
float phi3(float mu, float psi)
{
    return (1.0-mu)*psi;
}
```

### Rewritten (`P'`)

```c
float phi3(float mu, float psi)
{
    return (1.0F - mu) * psi;
}
```

## 25. `codenet:train:p02570:s511006684` (codenet)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `2`, cand `0`)
- **Sizes**: `-O0` 93 -> 84 B, `-Oz` 91 -> 91 B, gap 2 -> -7 B (`rel_reduction=4.5000`)
- **Readability**: LOC 8 -> 7, max_line 35 -> 31, avg_ident 2.31 -> 1.83, nesting 1 -> 1

### Original (`P`)

```c
#include<stdio.h>
int main(){
    int d,t,s;
    scanf("%d %d %d",&d,&t,&s);
    
    if(d <= t * s) printf("Yes\n");
    else printf("No\n");
    return 0;
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>
int main(){
    int d,t,s;
    scanf("%d %d %d",&d,&t,&s);
    puts(d<=t*s?"Yes":"No");
    return 0;
}
```

## 26. `codenet:train:p02570:s735682394` (codenet)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 93 -> 89 B, `-Oz` 91 -> 91 B, gap 2 -> -2 B (`rel_reduction=2.0000`)
- **Readability**: LOC 14 -> 11, max_line 31 -> 34, avg_ident 2.56 -> 2.00, nesting 2 -> 2

### Original (`P`)

```c
/*ABC176A*/

#include <stdio.h>

int main(){

    int d,t,s,kekka;
    scanf("%d %d %d",&d,&t,&s);

    kekka = t*s;

    if(d <= kekka){
        puts("Yes");
    }
    else{
        puts("No");
    }
    return 0;

}
```

### Rewritten (`P'`)

```c
#include <stdio.h>

int main() {
    int d, t, s;
    scanf("%d %d %d", &d, &t, &s);

    if (d <= t * s) {
        puts("Yes");
    } else {
        puts("No");
    }
    return 0;
}
```

## 27. `codenet:train:p02570:s549537219` (codenet)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 93 -> 89 B, `-Oz` 91 -> 91 B, gap 2 -> -2 B (`rel_reduction=2.0000`)
- **Readability**: LOC 13 -> 11, max_line 28 -> 28, avg_ident 2.21 -> 2.00, nesting 2 -> 1

### Original (`P`)

```c
#include<stdio.h>
int main(void)
{
	int d,t,s,x;
	scanf("%d %d %d",&d,&t,&s);
	if(d<=t*s){
		printf("Yes\n");
	}
	else{
		printf("No\n");
	}
	return 0;
}
```

### Rewritten (`P'`)

```c
#include<stdio.h>
int main(void)
{
	int d,t,s;
	scanf("%d %d %d",&d,&t,&s);
	if(d <= t*s)
		puts("Yes");
	else
		puts("No");
	return 0;
}
```

## 28. `exebench:train_real_simple_io:0004004` (exebench)

- **Teacher**: `openrouter:qwen/qwen3-coder` (`apache-2.0`, shard `1`, cand `0`)
- **Sizes**: `-O0` 30 -> 8 B, `-Oz` 3 -> 3 B, gap 27 -> 5 B (`rel_reduction=0.8148`)
- **Readability**: LOC 7 -> 4, max_line 176 -> 32, avg_ident 5.80 -> 15.00, nesting 1 -> 1

### Original (`P`)

```c
static int check_all_flags( void )
{
    int ret = 0;
    int cpu0 = 0, cpu1 = 0;
# 1375 "/scratch/repos/new/home/jordi_armengol_estape/c-scraper/outputs/2022-01-22/02-19-57/repos/anasazi/POP-REU-Project/refs/heads/master/pkgs/apps/x264/src/tools/checkasm.c"
    return ret;
}
```

### Rewritten (`P'`)

```c
static int check_all_flags(void)
{
    return 0;
}
```

## 29. `exebench:train_real_simple_io:0000275` (exebench)

- **Teacher**: `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` (`apache-2.0`, shard `0`, cand `1`)
- **Sizes**: `-O0` 48 -> 16 B, `-Oz` 5 -> 5 B, gap 43 -> 11 B (`rel_reduction=0.7442`)
- **Readability**: LOC 7 -> 4, max_line 25 -> 28, avg_ident 2.50 -> 5.00, nesting 1 -> 1

### Original (`P`)

```c
int int_converter(char x)
{
 int y=0;
 y=(int)x+256;
 y=y%256;
 return y;
}
```

### Rewritten (`P'`)

```c
int int_converter(char x)
{
    return (unsigned char)x;
}
```

## 30. `exebench:train_real_simple_io:0004138` (exebench)

- **Teacher**: `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` (`apache-2.0`, shard `0`, cand `0`)
- **Sizes**: `-O0` 63 -> 45 B, `-Oz` 18 -> 18 B, gap 45 -> 27 B (`rel_reduction=0.4000`)
- **Readability**: LOC 6 -> 7, max_line 25 -> 22, avg_ident 2.00 -> 3.57, nesting 1 -> 1

### Original (`P`)

```c
int fact(int n)
{
 if (n)
  return n * fact(n - 1);
 return 1;
}
```

### Rewritten (`P'`)

```c
int fact(int n)
{
    int result = 1;
    while (n)
        result *= n--;
    return result;
}
```
