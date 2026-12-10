#!/bin/bash
# check_params.sh
# 引数: パラメタ説明文字列（改行入り） + "$@" が実際の引数

param_desc="$1"
shift  # 以降は実際の引数

# 配列に変換
IFS=$'\n' read -r -d '' -a param_lines <<< "$param_desc"$'\0'

num_args=$#
num_params=$((${#param_lines[@]}-1))

if [ "$num_args" -ne "$num_params" ]; then
    echo "パラメタの数 ($num_args) が正しくありません（$num_params 個必要です）:"
    for i in "${!param_lines[@]}"; do
        if [ $i -eq 0 ] ; then
        echo "${param_lines[i]}"
        else
        echo "$i. ${param_lines[i]}"
        fi
    done
    exit 1
fi

# OKの場合は終了コード 0
exit 0
