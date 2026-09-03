python -m lerobot.async_inference.robot_client \
    --robot.type=astrabot \
    --task="pick the blue 24-well plate from the table and place it into the brown box" \
    --server_address=192.168.123.246:1234 \
    --policy_type=smolvla \
    --pretrained_name_or_path=/home/nibs/lerobot_ws/lerobot-0.6.1/checkpoints/150000_0828_0954/150000/pretrained_model_migrated \
    --policy_device=cuda \
    --actions_per_chunk=50 \
    --chunk_size_threshold=0.3 \
    --aggregate_fn_name=weighted_average \
    --debug_visualize_queue_size=True \
    --fps 15 \
    --use_rtc=True \
    --rtc_config.execution_horizon=10
    # RTC 模式下:重叠动作按"替换"语义处理(aggregate_fn_name 失效);观测仍按 chunk_size_threshold
    # 节奏发送,阈值越接近 1 重规划越频繁;回退普通模式用 --use_rtc=False
