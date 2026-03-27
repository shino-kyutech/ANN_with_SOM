// 3個の整数パラメタ（p1, p2, p3) をキーボード（stdin）から受け取る会話型の処理を行う関数を作りたい．
// それぞれのパラメタを入力させるときには，対応するプロンプトを表示する．
// 入力が負のときは，最初のパラメタに戻ってやり直す．ただし，最初のパラメタで負のときは，この関数全体を終了する．
// 入力が完了したら，パラメタを表示して，確認後，やり直すか「指定した関数」を実行する．
// INPUT_HYPER_PARAMETER は，最初からパラメタをファイルから与えるときのファイル名を与えるマクロ

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define STACK_SIZE 5

int main(void) {

	FILE *fp = stdin;
	char line[4000], *cmdline, *file_name;
	FILE *fp2;

	FILE *fp_stack[STACK_SIZE]; 
	int fp_stack_top = 0;

	#ifdef INPUT_HYPER_PARAMETER
	if((fp_stack[0] = fopen(INPUT_HYPER_PARAMETER, "rb")) NULL) {
		fprintf(stderr, "cannot open %s\n", INPUT_HYPER_PARAMETER);
		return -1;
	}
	#else
	fp_stack[0] = stdin;
	#endif

	int p1, p2, p3;									// パラメタ
	char *prompt[] = { "nc1", "nc2", "nc3" }; 		// 入力プロンプト
	char *comfirm = "\"q\" to quit, any other to re-enter: ";
	int *p_prm[] = { &p1, &p2, &p3 };				// 受け取るパラメタ変数のポインタ
	int num_prm = sizeof(p_prm) / sizeof(p_prm[0]);	// パラメタ数

    while(1) {
    	int pn = 0;	// 入力完了したパラメタ数
    	while(pn < num_prm) {
	    	FILE *fp = fp_stack[fp_stack_top];
    		if(fp == stdin) fprintf(stderr, "%s = ", prompt[pn]);
    		cmdline = fgets(line, 900, fp);
    		if(fp != stdin) fprintf(stderr, "line = %s\n", line); // ファイルからの入力をエコーバック
	        if(cmdline == NULL) {				// EOF 
				if(fp_stack_top == 0) break;	// トップレベルなら終了（この後どうするかに注意）
				fclose(fp);
				fp_stack_top--;					// 一つ上のファイルに戻す
				pn = 0; 						// 最初のパラメタからやり直す
				continue;
			}
			if(line[0] == '\n') continue; 		// 空行は，やり直し．
			if(line[0] == '<') {	// 入力を切り替える
				for(file_name = line + 1; *file_name == ' '; file_name++);	// '<' に続く空白をスキップ
				file_name[strlen(file_name) - 1] = 0;						// 行末の '\n' を除去
				FILE *fp_temp;
				if(( fp_temp = fopen(file_name, "r")) == NULL) {
					fprintf(stderr, "Cannot open, file = %s\n", file_name);
				} else if(fp_stack_top < STACK_SIZE - 1) {
					fp_stack[++fp_stack_top] = fp = fp_temp;	// ファイルをスタックに積む
				} else {
					fprintf(stderr, "fp stack overflow!\n");
				}
				pn = 0; // 最初のパラメタからやり直す
				continue;
			}
			char *endptr;
			long val = strtol(line, &endptr, 10);
			if(endptr == line) {
				fprintf(stderr, "invalid input\n");
				continue;
			}
	        if(fp == stdin) fprintf(stderr, "%s = %d\n", prompt[pn], (int)val);
	        *(p_prm[pn++]) = (int)val;
	        if(val < 0) {				// 負の値が来たら終了
				if(fp_stack_top == 0) break;	// トップレベルなら終了（この後どうするかに注意）
				fclose(fp);
				fp_stack_top--;					// 一つ上のファイルに戻す
				pn = 0; 						// 最初のパラメタからやり直す
				continue;
	        }
		}
		if(pn != num_prm) break;

		if(fp == stdin) {
			// 	入力されたパラメータを表示して確認して，続行か，入力し直すか？（stdin のときのみ）	
			fprintf(stderr, "run with");
			for(int i = 0; i < num_prm; i++) fprintf(stderr, " %s = %d", prompt[i], *(p_prm[i]));
			fprintf(stderr, "\n");
			fprintf(stderr, "%s ", comfirm);
		}
		cmdline = fgets(line, 900, fp);
		if(line[0] == 'q') break;
		if(line[0] != '\n') continue; // 以下を実行しないで，入力ループに戻る．
		// 入力されたパラメタで以下を実行する．（ここでは，メッセージを表示するのみ）
		fprintf(stderr, "run with");
		for(int i = 0; i < num_prm; i++) fprintf(stderr, " %s = %d", prompt[i], *(p_prm[i]));
		fprintf(stderr, "\n");
	}
	return 0;
}
