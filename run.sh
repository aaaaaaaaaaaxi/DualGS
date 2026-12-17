conda activate dualgs

pip install submodules/diff-gaussian-rasterization --no-build-isolation
pip install submodules/simple-knn --no-build-isolation
pip install submodules/fused-ssim --no-build-isolation
pip install -r requirements.txt

nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/HiFi4G_Dataset/4K_Actor3_Violin/image_white_undistortion \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/4K_Actor3_Violin \
  --frame_st 0 --frame_ed 200 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_4K_Actor3_Violin.log 2>&1 &

nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/DualGS_Dataset/4K_Actor3_Pipa/4K_Actor3_Pipa/image_white_undistortion \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/4K_Actor3_Pipa_1 \
  --frame_st 50 --frame_ed 100 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 1 \
  --parallel_load \
  -r 2 > logs/train_4K_Actor3_Pipa_1.log 2>&1 &

python render.py -m <path to trained model> -st 0 -e 200 --parallel_load # Generate renderings


nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_3 \
  --frame_st 0 --frame_ed 100 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_caiyunzhuiyue_3.log 2>&1 &

  

nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_8 \
  --frame_st 900 --frame_ed 1000 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_caiyunzhuiyue_8.log 2>&1 &


nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_9 \
  --frame_st 1000 --frame_ed 1100 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_caiyunzhuiyue_9.log 2>&1 &

nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_14 \
  --frame_st 1400 --frame_ed 1500 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_caiyunzhuiyue_14.log 2>&1 &


nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_30 \
  --frame_st 0 --frame_ed 100 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_caiyunzhuiyue_30.log 2>&1 &




# Generate renderings
python render.py \
 -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue_8 \
 -st 900 -e 1000 \
 --parallel_load 


# 只训练joint
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/joint_caiyunzhuiyue_0 \
  --frame_st 0 --frame_ed 500 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 1 \
  --parallel_load \
  -r 2 > logs/train_joint_caiyunzhuiyue_0.log 2>&1 &



# 检测
CUDA_LAUNCH_BLOCKING=1 python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/guzheng/toning_alpha \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/guzheng_0 \
  --frame_st 0 --frame_ed 200 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2


# 训练古筝
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/guzheng/toning_alpha \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/guzheng_16 \
  --frame_st 6700 --frame_ed 6900 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_guzheng_24.log 2>&1 &


# 训练黄梅戏
CUDA_LAUNCH_BLOCKING=1 nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang/color_frames_lut \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_old_lut/huangmeixi \
  --frame_st 0 --frame_ed 110 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_0_debug.log 2>&1 &


nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang/color_frames_lut \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_old_lut/huangmeixi_920_930 \
  --frame_st 920 --frame_ed 930 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_920_930.log 2>&1 &

nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang/color_frames_lut \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_old_lut/huangmeixi_990_1000 \
  --frame_st 990 --frame_ed 1000 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_990_1000.log 2>&1 &



CUDA_VISIBLE_DEVICES=5 nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang/color_frames_lut \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_old_lut/huangmeixi \
  --frame_st 1780 --frame_ed 1800 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_17.log 2>&1 &


# 冯素珍
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_fusuzhen/rgba \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/fengsuzhen_0_200 \
  --frame_st 200 --frame_ed 400 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_fengsushen_200_400.log 2>&1 &


# 黄梅戏 lilang_new 110-200帧（帧目录已去掉前导0：000110 -> 110）
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/segments/huangmeixi_110_200 \
  --frame_st 110 --frame_ed 200 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_110_200.log 2>&1 &


# 黄梅戏 lilang_new 870-880帧（帧目录已去掉前导0：000870 -> 870）
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/segments/huangmeixi_870_880 \
  --frame_st 870 --frame_ed 880 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_870_880.log 2>&1 &


# 黄梅戏 lilang_new 200-300帧
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/segments/huangmeixi_200_300 \
  --frame_st 200 --frame_ed 300 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_200_300.log 2>&1 &


# 黄梅戏 lilang_new 300-400帧
nohup python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/segments/huangmeixi_300_400 \
  --frame_st 300 --frame_ed 400 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_300_400.log 2>&1 &