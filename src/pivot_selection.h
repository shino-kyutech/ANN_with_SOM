#include "sketch.h"


// int num_samples;
// ftr_type *ftr;
typedef struct {
    int num_samples;
    ftr_type *ftr;
} ftr_sample;

//    pivot_type *pivot;                      // ピボット
//    struct_dataset *ds_sample;              // ピボット評価（検索精度（recall））のための（小さな）サンプルデータセット
//    struct_dataset *ds_sample_QBP;          // QBP（2値量子化）によるピボット選択を行うためのサンプルデータセット
//    struct_dataset *ds_query;               // 質問データセット
//    ftr_type med;                           // サンプルデータセットの中央値
//    #ifdef TERNARY_QUANTIZATION
//    double *ave, *stdev;
//    #endif
//    struct_query_sketch *query_sketch;      // 検索のための構造体（質問，bd, idx, tbl, answer）
//    #ifndef NUM_NN
//        answer_type *correct_answer;            // 正解情報（data_num，dist）
//        answer_type *answer;                    // 検索時の解（data_num，dist または score）
//    #else
//        answer_type_NN *correct_answer;         // 正解情報 NUM_NN 個の（data_num，dist）
//        answer_type *answer;                    // 検索時の解（data_num，dist または score）
//    #endif
//    sketch_type *sketch;                    // サンプルデータのスケッチ
//    sketch_type *y_sketch;                  // サンプルデータのスケッチ（一時退避用）
//    struct_bucket *bucket;                  // サンプルデータセットのバケット表
//    struct_bucket *y_bucket;                // サンプルデータセットのバケット表（一時退避用）
//    ftr_sample *sample_for_QBP;                 // QBPのためのサンプルデータ
//    ftr_sample *sample_for_radius;           // 半径計算のためのサンプルデータ
//    #ifdef DUAL_SAMPLE_DS
//        struct_dataset *ds_sample_2;            // ピボット評価（検索精度（recall））のためのもう一つの（小さな）サンプルデータセット
//        #ifndef NUM_NN
//            answer_type *correct_answer_2;          // 正解情報2（data_num，dist）
//        #else
//            answer_type_NN *correct_answer_2;       // 正解情報2 NUM_NN（data_num，dist）
//        #endif
//        sketch_type *sketch_2;                  // サンプルデータ2のスケッチ
//        struct_bucket *bucket_2;                // サンプルデータセット2のバケット表
//    #endif
typedef struct {
    pivot_type *pivot;                      // ピボット
    struct_dataset *ds_sample;              // ピボット評価（検索精度（recall））のための（小さな）サンプルデータセット
    struct_dataset *ds_sample_QBP;          // QBP（2値量子化）によるピボット選択を行うためのサンプルデータセット
    struct_dataset *ds_query;               // 質問データセット
    ftr_type med;                           // サンプルデータセットの中央値
    #ifdef TERNARY_QUANTIZATION
    double *ave, *stdev;
    #endif
    struct_query_sketch **query_sketch;      // 検索のための構造体（質問，bd, idx, tbl, answer）
    #ifndef NUM_NN
        answer_type *correct_answer;            // 正解情報（data_num，dist）
        answer_type *answer;                    // 検索時の解（data_num，dist または score）
    #else
        answer_type_NN *correct_answer;         // 正解情報 NUM_NN 個の（data_num，dist）
        answer_type *answer;                    // 検索時の解（data_num，dist または score）
    #endif
    sketch_type *sketch;                    // サンプルデータのスケッチ
    sketch_type *y_sketch;                  // サンプルデータのスケッチ（一時退避用）
    struct_bucket *bucket;                  // サンプルデータセットのバケット表
    struct_bucket *y_bucket;                // サンプルデータセットのバケット表（一時退避用）
    ftr_sample *sample_for_QBP;                 // QBPのためのサンプルデータ
    ftr_sample *sample_for_radius;           // 半径計算のためのサンプルデータ
    #ifdef MAKE_PIVOT_FROM_OUTLIER
    int *outlier, num_outliers;                 // QBPのためのサンプルから取り出したoutlierおよびその個数
    #endif
    #ifdef DUAL_SAMPLE_DS
        struct_dataset *ds_sample_2;            // ピボット評価（検索精度（recall））のためのもう一つの（小さな）サンプルデータセット
        #ifndef NUM_NN
            answer_type *correct_answer_2;          // 正解情報2（data_num，dist）
        #else
            answer_type_NN *correct_answer_2;       // 正解情報2 NUM_NN（data_num，dist）
        #endif
        sketch_type *sketch_2;                  // サンプルデータ2のスケッチ
        struct_bucket *bucket_2;                // サンプルデータセット2のバケット表
    #endif
    #ifdef EVAL_BY_RANK_SCORE
        ftr_sample *sample_data, *sample_query; // データ例（データセットから乱択する）
        dist_type **real_distance; // real_distance[q][i] = DISTANCE(query[q], data[i])
        dist_type **projected_distance; // projected_distance[q][i] = priority(query[q], data[i]) （射影距離：ここではpriority）
        int *d_idx; // index of data for shuffle
        int num_resampled_data, num_resampled_queries;
        sketch_type *sketch_backup;                    // サンプルデータのスケッチ
        struct_query_sketch **query_sketch_backup;      // 検索のための構造体（質問，bd, idx, tbl, answer）
    #endif
} struct_work_for_pivot_selection;

void get_sample(struct_dataset *ds, ftr_sample *sample);
#ifdef MAKE_PIVOT_FROM_OUTLIER
void get_outlier(struct_work_for_pivot_selection *work);
#endif
void get_kNN_sample(ftr_sample *sample_data, ftr_sample *sample_query, struct_dataset *ds_sample);
ftr_type get_median(struct_dataset *ds);
void get_ave_stdev(struct_dataset *ds, double **ave, double **stdev);
//void select_pivot_QBP(pivot_type *pivot, ftr_type median, ftr_sample *sample, struct_dataset *ds, int nt);
void select_pivot_QBP(struct_work_for_pivot_selection *work, int nt);
void select_pivot_random_QBP(pivot_type *pivot, ftr_type median, struct_dataset *ds);
void select_pivot_random(pivot_type *pivot, ftr_type median, struct_dataset *ds);
double collision(int num_sk, sketch_type sk[]);
double variance(ftr_element_type a[], int n);
double correl(dist_type a[], dist_type b[], int n);

// wide スケッチ用は，まずは，QBP のみで 
// optimize_pivot_by_precision // LS and AIR
#ifdef USE_AIR
void optimize_pivot_by_precision_AIR_flip(struct_work_for_pivot_selection *work);
#ifdef EVAL_BY_RANK_SCORE
void optimize_pivot_by_rank_score_AIR(struct_work_for_pivot_selection *work);
#endif
#ifdef USING_CORRELATION
void optimize_pivot_by_correlation_AIR(struct_work_for_pivot_selection *work);
void find_rotation_by_AIR_using_correlation(struct_work_for_pivot_selection *work, int *rotation);
#endif
void find_rotation_by_AIR(struct_work_for_pivot_selection *work, int *rotation);
#if defined(DUAL_SAMPLE_DS)
struct_work_for_pivot_selection *new_work_for_pivot_selection(int patrition_type, char *sample_dataset_file, char *sample_dataset_file_2, char *sample_dataset_QBP, char *query_file, char *answer_file, char *answer_file_2);
#elif defined(EVAL_BY_RANK_SCORE)
struct_work_for_pivot_selection *new_work_for_pivot_selection(int patrition_type, char *sample_dataset_file, char *sample_dataset_QBP, char *query_file);
#else
struct_work_for_pivot_selection *new_work_for_pivot_selection(int patrition_type, char *sample_dataset_file, char *sample_dataset_QBP, char *query_file, char *answer_file);
#endif
void make_sketch(struct_work_for_pivot_selection *work, int mode);
#ifdef EVAL_BY_RANK_SCORE
void make_data_sketch(struct_work_for_pivot_selection *work);
#endif
void remake_sketch(int dim);
void make_y_sketch(struct_work_for_pivot_selection *work, int dim);
void modify_sketch(struct_work_for_pivot_selection *work, int dim, int mode);
// void make_sample_sketch(int dim, int samplesize);
// void make_dbsample_sketch(int dim, int samplesize);
// void make_query_sketch(int num_queries, struct_query_sketch qs[]);

void make_query_sketch_for_resample(int resampling_size, struct_work_for_pivot_selection *work, int mode);
// void remake_query_sketch(int dim);
void remake_query_sketch_for_resample(int dim, int resampling_size, struct_work_for_pivot_selection *work);
void resample_query(int samplesize, struct_work_for_pivot_selection *work);
#ifdef EVAL_BY_RANK_SCORE
void resample_data(struct_work_for_pivot_selection *work);
#endif
double precision_resample_cursor_2_n(int num_K, int resample_size, int mode, double *prec, struct_work_for_pivot_selection *work);
#ifdef EVAL_BY_SEQUENTIAL_FILTERING
double precision_resample_by_sequential_filtering(int obj, int resampling_size, int mode, double *prec, struct_work_for_pivot_selection *work);
#endif
#ifdef USING_CORRELATION
double evaluation_by_correlation_of_distance_and_priority(int resampling_size, struct_work_for_pivot_selection *work);
#endif
void make_idx_bkt(sketch_type sk[], int num_data, int **idx, int **bkt);
int difference_QBP(int dim, ftr_type c1, ftr_type c2);
int difference_SQBP(ftr_type c1, ftr_type c2, int used[], int num_used);
int difference_CSQBP(ftr_type c1, ftr_type c2, int j_start, int num_j);
#ifdef PRE_ROTATION
void pre_rotation_dataset(struct_dataset *ds, int *rotation);
#endif
#ifdef EVAL_BY_RANK_SCORE
int find_pivot_for_dist(int idx[], dist_type d[], int i, int j);
int partition_by_pivot_for_dist(int idx[], dist_type d[], int i, int j, dist_type piv);
void quick_sort_for_dist(int idx[], dist_type d[], int i, int j);
void start_score_by_ranking(void);
double score_by_ranking(struct_work_for_pivot_selection *work, int mode);
double score_by_kNN_ranking(struct_work_for_pivot_selection *work, int mode);
void rank_for_dist(int idx[], int rank[], int n);
#endif
#endif // USE_AIR
#ifndef TERNARY_QUANTIZATION
void make_pivot_center_for_QBP(int dim, ftr_type quantized, ftr_type center, ftr_type med);
#else
void make_pivot_center_for_QBP(int dim, ftr_type quantized, ftr_type center, double ave[], double stdev[]);
#endif
void make_pivot_center_for_SQBP(pivot_type *pivot, int dim, ftr_type center, ftr_type med);
dist_type compute_rad(pivot_type *pivot, int dim, ftr_sample *sample);
dist_type compute_unbalanced_rad(pivot_type *pivot, int dim, ftr_sample *sample);
void insert(int a[], int i);
void shuffle(int a[], int n, int m);
