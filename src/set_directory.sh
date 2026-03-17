#!/bin/bash

# $1 = HDD or SATA or SSD for dataset and sftr
if [ $# -ne 2 ] ; then
dataset=DEEP1B
else
dataset=$2
fi

if [ $dataset == LAION2B ] ; then

	if [ $HOSTNAME == Gamma ] ; then
		echo "set_directory Gamma LAION2B: Storage = $1" >&2

#		ds_dir="/mnt/h/LAION2B/dataset"			# データセット
#		qr_dir="/mnt/h/LAION2B/query"			# 質問 (ftr) と正解 (csv)
#		pv_dir="/mnt/h/LAION2B/pivot"			# ピボット (csv)
#		bk_dir="/mnt/h/LAION2B/bkt"				# バケット (HDD 10TB)
#		sm_dir="/mnt/h/LAION2B/smap"				# smap射影像 (HDD 10TB)
		if [ $1 == GEN4 ] ; then
		ds_dir="/mnt/h/LAION2B/dataset"			# データセット
		qr_dir="/mnt/h/LAION2B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/h/LAION2B/pivot"			# ピボット (csv)
		bk_dir="/mnt/h/LAION2B/bkt"				# バケット (HDD 10TB)
		elif [ $1 == INTEL ] ; then
		ds_dir="/mnt/g/LAION2B/dataset"			# データセット
		qr_dir="/mnt/g/LAION2B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/g/LAION2B/pivot"			# ピボット (csv)
		bk_dir="/mnt/g/LAION2B/bkt"				# バケット (HDD 10TB)
		else
		ds_dir="/mnt/delta/e/LAION2B/dataset"			# データセット
		qr_dir="/mnt/delta/e/LAION2B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/delta/e/LAION2B/pivot"			# ピボット (csv)
		bk_dir="/mnt/delta/e/LAION2B/bkt"				# バケット (HDD 10TB)
		fi
		sm_dir="/mnt/delta/e/LAION2B/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム

	elif [ $HOSTNAME == Delta ] ; then
		echo "set_directory Delta LAION2B: Storage = $1" >&2

		if [ $1 == SATA ] ; then
			echo "FTR ON SSD (Sumsung, SATA)" >&2
			ds_dir="/mnt/e/LAION2B/dataset"			# データセット
			sf_dir="/mnt/e/LAION2B/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD (ADATA, M.2)" >&2
			ds_dir="/mnt/g/LAION2B/dataset"			# データセット
			sf_dir="/mnt/g/LAION2B/sftr"				# sftr データセット
		elif [ $1 == INTEL ] ; then
			echo "FTR ON SSD (INTEL, M.2)" >&2
			ds_dir="/mnt/f/LAION2B/dataset"			# データセット
			sf_dir="/mnt/f/LAION2B/sftr"				# sftr データセット
		fi

#		ds_dir="/mnt/e/LAION2B/dataset"			# データセット
		qr_dir="/mnt/e/LAION2B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/e/LAION2B/pivot"			# ピボット (csv)
		bk_dir="/mnt/e/LAION2B/bkt"				# バケット (HDD 10TB)
		sm_dir="/mnt/e/LAION2B/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム

	elif [ $HOSTNAME == ALPHA ] ; then
		echo "set_directory Alpha LAION2B: Storage = $1" >&2

		if [ $1 == SATA ] ; then
			echo "FTR ON SSD (Sumsung, SATA)" >&2
			ds_dir="/mnt/h/LAION2B/dataset"			# データセット
			sf_dir="/mnt/h/LAION2B/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD (ADATA, M.2)" >&2
			ds_dir="/mnt/h/LAION2B/dataset"			# データセット
			sf_dir="/mnt/h/LAION2B/sftr"				# sftr データセット
		elif [ $1 == INTEL ] ; then
			echo "FTR ON SSD (INTEL, M.2)" >&2
			ds_dir="/mnt/h/LAION2B/dataset"			# データセット
			sf_dir="/mnt/h/LAION2B/sftr"				# sftr データセット
		fi

#		ds_dir="/mnt/e/LAION2B/dataset"			# データセット
		qr_dir="/mnt/h/LAION2B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/h/LAION2B/pivot"			# ピボット (csv)
		bk_dir="/mnt/h/LAION2B/bkt"				# バケット (HDD 10TB)
		sm_dir="/mnt/h/LAION2B/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム

	fi

elif [ $dataset == DISA ] || [ $dataset == DISA_SQRT ] || [ $dataset == DECAF ] || [ $dataset == DECAF_SQRT ] || [ $dataset == DECAF_F_1500 ] ; then

	if [ $HOSTNAME == Gamma ] ; then
		echo "set_directory Gamma DECAF: Storage = $1" >&2

		if [ $dataset == DISA_SQRT ] || [ $dataset == DECAF_SQRT ] ; then
			if [ $1 == GEN4 ] ; then
				ds_dir="/mnt/h/YFCC100M_sqrt_450/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/h/YFCC100M_sqrt_450/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/h/YFCC100M_sqrt_450/pivot"			# ピボット (csv)
				bk_dir="/mnt/h/YFCC100M_sqrt_450/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/h/YFCC100M_sqrt_450/smap"				# smap射影像 (HDD 10TB)
			else
				ds_dir="/mnt/f/YFCC100M_sqrt_450/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/f/YFCC100M_sqrt_450/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/f/YFCC100M_sqrt_450/pivot"			# ピボット (csv)
				bk_dir="/mnt/f/YFCC100M_sqrt_450/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/f/YFCC100M_sqrt_450/smap"				# smap射影像 (HDD 10TB)
			fi
			pr_dir="/mnt/e/sketch_AIR_SIFT/src"						# ソースプログラム
		elif [ $dataset == DECAF_F_1500 ] ; then
			if [ $1 == GEN4 ] ; then
				ds_dir="/mnt/h/YFCC100M_f_1500/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/h/YFCC100M_f_1500/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/h/YFCC100M_f_1500/pivot"			# ピボット (csv)
				bk_dir="/mnt/h/YFCC100M_f_1500/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/h/YFCC100M_f_1500/smap"				# smap射影像 (HDD 10TB)
			else
				ds_dir="/mnt/f/YFCC100M_f_1500/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/f/YFCC100M_f_1500/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/f/YFCC100M_f_1500/pivot"			# ピボット (csv)
				bk_dir="/mnt/f/YFCC100M_f_1500/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/f/YFCC100M_f_1500/smap"				# smap射影像 (HDD 10TB)
			fi
			pr_dir="/mnt/e/sketch_AIR_SIFT/src"						# ソースプログラム
		else
			if [ $1 == HDD ] ; then
				echo "FTR ON HDD" >&2
				ds_dir="/mnt/e/DISA_h/dataset"			# データセット
				sf_dir="/mnt/e/DISA_h/sftr"				# sftr データセット
			elif [ $1 == SATA ] ; then
				echo "FTR ON SSD (Sumsung SATA)" >&2
				ds_dir="/mnt/e/DISA_h/dataset"			# データセット
				sf_dir="/mnt/e/DISA_h/sftr"				# sftr データセット
			elif [ $1 == ADATA ] ; then
				echo "FTR ON SSD (ADATA, M.2)" >&2
				ds_dir="/mnt/g/DISA_h/dataset"			# データセット
				sf_dir="/mnt/g/DISA_h/sftr"				# sftr データセット
			elif [ $1 == INTEL ] ; then
				echo "FTR ON SSD (INTEL, M.2)" >&2
				ds_dir="/mnt/g/DISA_h/dataset"			# データセット
				sf_dir="/mnt/g/DISA_h/sftr"				# sftr データセット
			elif [ $1 == SSD ] ; then
				echo "FTR ON SSD" >&2
				ds_dir="/mnt/g/DISA_h/dataset"			# データセット
				sf_dir="/mnt/g/DISA_h/sftr"				# sftr データセット
			elif [ $1 == GEN4 ] ; then
				echo "FTR ON M.2 gen4" >&2
				ds_dir="/mnt/h/DISA_h/dataset"			# データセット
				sf_dir="/mnt/h/DISA_h/sftr"				# sftr データセット
			fi

			qr_dir="/mnt/h/DISA_h/query"			# 質問 (ftr) と正解 (csv)
			pv_dir="/mnt/h/DISA_h/pivot"			# ピボット (csv)
			bk_dir="/mnt/g/DISA_h/bkt"				# バケット (HDD 10TB)
			sm_dir="/mnt/g/DISA_h/smap"				# smap射影像 (HDD 10TB)
			pr_dir="../src"						# ソースプログラム
		fi
	elif [ $HOSTNAME == ALPHA ] ; then
		echo "set_directory Alpha DECAF: Storage = $1" >&2

		if [ $1 == HDD ] ; then
			echo "FTR ON HDD" >&2
			ds_dir="/mnt/gamma/e/DISA_h/dataset"	# データセット
			sf_dir="/mnt/gamma/e/DISA_h/sftr"				# sftr データセット
		elif [ $1 == SATA ] ; then
			echo "FTR ON SATA" >&2
			ds_dir="/mnt/gamma/e/DISA_h/dataset"			# データセット
			sf_dir="/mnt/gamma/e/DISA_h/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD-SATA" >&2
			ds_dir="/mnt/gamma/f/DISA_h/dataset"			# データセット
			sf_dir="/mnt/gamma/g/DISA_h/sftr"				# sftr データセット
		elif [ $1 == INTEL ] ; then
			echo "FTR ON SSD" >&2
			ds_dir="/mnt/gamma/g/DISA_h/dataset"			# データセット
			sf_dir="/mnt/gamma/g/DISA_h/sftr"				# sftr データセット
		fi

		qr_dir="/mnt/gamma/e/DISA_h/query"		# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/gamma/e/DISA_h/pivot"			# ピボット (csv)
		bk_dir="/mnt/gamma/e/DISA_h/bkt"				# バケット (HDD 10TB)
		sm_dir="/mnt/gamma/e/DISA_h/smap"				# smap射影像 (HDD 10TB)
#		pv_dir="/mnt/g/AIR_for_DECAF/pivot"			# ピボット (csv)
#		bk_dir="/mnt/g/AIR_for_DECAF/bkt"				# バケット (HDD 10TB)
#		sm_dir="/mnt/g/AIR_for_DECAF/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム
	else
		# set_directory for Delta
		echo "set_directory Delta DECAF: Storage = $1" >&2
		if [ $dataset == DISA_SQRT ] || [ $dataset == DECAF_SQRT ] ; then
			if [ $1 == ADATA ] ; then
				ds_dir="/mnt/g/YFCC100M_sqrt_450/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/g/YFCC100M_sqrt_450/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/g/YFCC100M_sqrt_450/pivot"			# ピボット (csv)
				bk_dir="/mnt/g/YFCC100M_sqrt_450/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/g/YFCC100M_sqrt_450/smap"				# smap射影像 (HDD 10TB)
			else
				ds_dir="/mnt/f/YFCC100M_sqrt_450/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/f/YFCC100M_sqrt_450/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/f/YFCC100M_sqrt_450/pivot"			# ピボット (csv)
				bk_dir="/mnt/f/YFCC100M_sqrt_450/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/f/YFCC100M_sqrt_450/smap"				# smap射影像 (HDD 10TB)
			fi
			pr_dir="../src"						# ソースプログラム
		elif [ $dataset == DECAF_F_1500 ] ; then
			if [ $1 == ADATA ] ; then
				ds_dir="/mnt/g/YFCC100M_f_1500/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/g/YFCC100M_f_1500/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/g/YFCC100M_f_1500/pivot"			# ピボット (csv)
				bk_dir="/mnt/g/YFCC100M_f_1500/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/g/YFCC100M_f_1500/smap"				# smap射影像 (HDD 10TB)
			else
				ds_dir="/mnt/e/YFCC100M_f_1500/dataset"			# 質問 (ftr) と正解 (csv)
				qr_dir="/mnt/e/YFCC100M_f_1500/query"			# 質問 (ftr) と正解 (csv)
				pv_dir="/mnt/e/YFCC100M_f_1500/pivot"			# ピボット (csv)
				bk_dir="/mnt/e/YFCC100M_f_1500/bkt"				# バケット (HDD 10TB)
				sm_dir="/mnt/e/YFCC100M_f_1500/smap"				# smap射影像 (HDD 10TB)
			fi
			pr_dir="../src"						# ソースプログラム
		else
			if [ $1 == HDD ] ; then
				echo "FTR ON HDD" >&2
				ds_dir="/mnt/f/DISA_h/dataset"			# データセット
				sf_dir="/mnt/h/DISA_h/sftr"				# sftr データセット
			elif [ $1 == SATA ] ; then
				echo "FTR ON SATA" >&2
				ds_dir="/mnt/e/DISA_h/dataset"			# データセット
				sf_dir="/mnt/e/DISA_h/sftr"				# sftr データセット
			elif [ $1 == ADATA ] ; then
				echo "FTR ON SSD-SATA" >&2
				ds_dir="/mnt/g/DISA_h/dataset"			# データセット
				sf_dir="/mnt/g/DISA_h/sftr"				# sftr データセット
			elif [ $1 == INTEL ] ; then
				echo "FTR ON SSD (INTEL M.2)" >&2
				ds_dir="/mnt/f/DISA_h/dataset"			# データセット
				sf_dir="/mnt/f/DISA_h/sftr"				# sftr データセット
			fi

			qr_dir="/mnt/g/DISA_h/query"			# 質問 (ftr) と正解 (csv)
			pv_dir="/mnt/h/DISA_h/pivot"			# ピボット (csv)
			bk_dir="/mnt/g/DISA_h/bkt"				# バケット (HDD 2TB)
			sm_dir="/mnt/g/DISA_h/smap"				# smap射影像 (HDD 10TB)
			pr_dir="../src"						# ソースプログラム
		fi

	fi

elif [ $dataset == PUBMED23 ] ; then

	if [ $HOSTNAME == Gamma ] ; then
		main="/mnt/h/PUBMED23"
		pr_dir="/mnt/u/ANN_with_SOM/src"
	elif [ $HOSTNAME == ALPHA ] ; then
		main="/mnt/h/PUBMED23"
		pr_dir="/mnt/u/ANN_with_SOM/src"
	elif [ $HOSTNAME == Delta ] ; then
		main="/mnt/ssd/PUBMED23"
		pr_dir="/mnt/u/ANN_with_SOM/src"
	else
		main="/mnt/g/PUBMED23"
#		pr_dir="/mnt/u/sketch_AIR_SIFT/src"
		pr_dir="/mnt/u/ANN_with_SOM/src"
	fi

	ds_dir=$main"/dataset"
	qr_dir=$main"/query"
	pv_dir=$main"/pivot"
	bk_dir=$main"/bkt"

elif [ $dataset == MNIST ] ; then

	if [ $HOSTNAME == Gamma ] ; then
		main="/mnt/e/MNIST"
		share="/mnt/u/MNIST"
		pr_dir="/mnt/u/TeamDoubleFiltering-SOM/src"
	elif [ $HOSTNAME == ALPHA ] ; then
		main="/mnt/e/MNIST"
		share="/mnt/u/MNIST"
		pr_dir="/mnt/u/TeamDoubleFiltering-SOM/src"
	else
		main="/mnt/e/MNIST"
		share="/mnt/u/MNIST"
		pr_dir="/mnt/u/ANN_with_SOM/src"
	fi

	ds_dir=$main"/dataset"
	qr_dir=$share"/query"
	pv_dir=$share"/pivot"
	bk_dir=$main"/bkt"

else 
	# DEEP1B
	if [ $HOSTNAME == Gamma ] ; then
		echo "set_directory Gamma DEEP1B: Storage = $1" >&2

		if [ $1 == HDD ] ; then
			echo "FTR ON HDD" >&2
			ds_dir="/mnt/e/Deep1B/dataset"			# データセット
			sf_dir="/mnt/e/Deep1B/sftr"				# sftr データセット
		elif [ $1 == SATA ] ; then
			echo "FTR ON SATA" >&2
			ds_dir="/mnt/e/DISA_h/dataset"			# データセット
			sf_dir="/mnt/e/DISA_h/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD-SATA" >&2
			ds_dir="/mnt/f/DISA_h/dataset"			# データセット
			sf_dir="/mnt/g/DISA_h/sftr"				# sftr データセット
		elif [ $1 == INTEL ] ; then
			echo "FTR ON SSD" >&2
			ds_dir="/mnt/g/Deep1B/dataset"			# データセット
			sf_dir="/mnt/g/Deep1B/sftr"				# sftr データセット
		elif [ $1 == GEN4 ] ; then
			echo "FTR ON M.2 GEN4" >&2
			ds_dir="/mnt/h/Deep1B/dataset"			# データセット
			sf_dir="/mnt/h/Deep1B/sftr"				# sftr データセット
		fi

		qr_dir="/mnt/e/Deep1B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/e/Deep1B/pivot"			# ピボット (csv)
		bk_dir="/mnt/e/Deep1B/bkt"				# バケット (HDD 10TB)
		sm_dir="/mnt/e/Deep1B/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム

	elif [ $HOSTNAME == ALPHA ] ; then
		echo "set_directory Alpha DEEP1B: Storage = $1" >&2

		if [ $1 == HDD ] ; then
			echo "FTR ON HDD" >&2
			ds_dir="/mnt/g/Deep1B/dataset"			# データセット
			sf_dir="/mnt/g/Deep1B/sftr"				# sftr データセット
		elif [ $1 == SATA ] ; then
			echo "FTR ON SATA" >&2
			ds_dir="/mnt/e/Deep1B/dataset"			# データセット
			sf_dir="/mnt/e/Deep1B/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD-SATA" >&2
			ds_dir="/mnt/f/Deep1B/dataset"			# データセット
			sf_dir="/mnt/g/Deep1B/sftr"				# sftr データセット
		elif [ $1 == INTEL ] ; then
			echo "FTR ON SSD" >&2
			ds_dir="/mnt/g/Deep1B/dataset"			# データセット
			sf_dir="/mnt/g/Deep1B/sftr"				# sftr データセット
		fi

		qr_dir="/mnt/g/Deep1B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/g/Deep1B_alpha/pivot"		# ピボット (csv)
		bk_dir="/mnt/g/Deep1B_alpha/bkt"		# バケット (HDD 10TB)
		sm_dir="/mnt/g/Deep1B_alpha/smap"		# smap射影像 (HDD 10TB)
		pr_dir="../src"							# ソースプログラム

	else

	# set_directory for Delta
		echo "set_directory Delta DEEP1B: Storage = $1" >&2

		if [ $1 == HDD ] ; then
			echo "FTR ON HDD" >&2
			ds_dir="/mnt/h/Deep1B/dataset"			# データセット
			sf_dir="/mnt/h/Deep1B/sftr"				# sftr データセット
		elif [ $1 == SATA ] ; then
			echo "FTR ON SATA" >&2
			ds_dir="/mnt/e/Deep1B/dataset"			# データセット
			sf_dir="/mnt/e/Deep1B/sftr"				# sftr データセット
		elif [ $1 == ADATA ] ; then
			echo "FTR ON SSD-ADATA" >&2
			ds_dir="/mnt/g/Deep1B/dataset"			# データセット
			sf_dir="/mnt/g/Deep1B/sftr"				# sftr データセット
		elif [ $1 == SSD ] ; then
			echo "FTR ON SSD" >&2
			ds_dir="/mnt/ssd/Deep1B/dataset"			# データセット
			sf_dir="/mnt/ssd/Deep1B/sftr"				# sftr データセット
		fi

		qr_dir="/mnt/h/Deep1B/query"			# 質問 (ftr) と正解 (csv)
		pv_dir="/mnt/h/Deep1B/pivot"			# ピボット (csv)
		bk_dir="/mnt/h/Deep1B/bkt"				# バケット (HDD 2TB)
		sm_dir="/mnt/h/Deep1B/smap"				# smap射影像 (HDD 10TB)
		pr_dir="../src"						# ソースプログラム

	fi

fi
