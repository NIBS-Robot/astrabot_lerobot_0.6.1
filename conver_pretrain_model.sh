cd /home/nibs/lerobot_ws/lerobot-0.6.1
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python src/lerobot/processor/migrate_policy_normalization.py \
     --pretrained-path /home/nibs/lerobot_ws/lerobot-0.6.1/checkpoints/150000_0828_0954/150000/pretrained_model