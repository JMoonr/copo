_base_ = ['base_100x200.py']

point_cloud_range = [-51.2, -25.6, -2.3, 51.2, 25.6, 1.7]
_dim_ = 256

model = dict(
    te_feat_adapter=dict(
        adapter_cls='TrafficElementAdapterCBAM',
        in_channels=[256] * 4,
        out_channels=[256] * 4,
        with_sattn=False,
    ),

    bev_constructor=dict(
        encoder=dict(
            num_layers=3,
            with_cp=True,
        ),
    ),

    lc_head=dict(
        num_lane=1800,
        num_lanes_one2one=300,
        k_one2many=5,

        use_nn_embedding_for_query=True,

        num_non_road_sign_attrs=4,

        transformer=dict(
            decoder=dict(
                donot_exchange_query_pos_when_use_refpt_qpos=True,
                use_refpt_qpos=True,
                refpt_pos_layer='septs_xyz',
                with_lclc_relation_attn_bias=True,
                relation_embedding=dict(
                    type='PositionRelationEmbedding',
                    embed_dim=32 * 2,
                    num_heads=8,
                    num_lanes_one2one=300,
                    add_angle_relation=True,
                    add_deltaxy_relation=True,
                    norm_xy=False,
                    with_parallel_case=True
                ),
                transformerlayers=dict(
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            batch_first=True,
                            embed_dims=_dim_,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='LaneAttention',
                            batch_first=True,
                            num_sampled_points=11,
                            num_offset_points=4,
                            embed_dims=_dim_)
                        ],
                ),
            ),
        ),

        loss_bbox=dict(type='SampleBezierL1Loss', loss_weight=0.05, num_samples=11),
        loss_iou=dict(type='SampleBezierChamferLoss', loss_weight=0.02, num_samples=11, p=1),
        train_cfg=dict(
            assigner=dict(
                type='LaneHungarianAssigner',
                cls_cost=dict(type='FocalLossCost', weight=1.5),
                reg_cost=dict(type='SampleBezierL1Cost', weight=0.05),
                iou_cost=dict(type='SampleBezierChamferCost', weight=0.02, p=1))),
    ),

    te_head=dict(
        loss_cls=dict(loss_weight=2.0),
        loss_bbox=dict(loss_weight=5.0),
        loss_iou=dict(loss_weight=2.0),
        train_cfg=dict(
            assigner=dict(
                cls_cost=dict(weight=2.0),
                reg_cost=dict(weight=5.0),
                iou_cost=dict(weight=2.0),
        ),
    ),
    ),
    lclc_head=dict(
        type='CustomTopoLLHead',
        only_use_septs=True,
        only_use_xy=True,
        use_espt_diff=True,

        nce_loss_weight=0.1,
        nce_num_pos=1,
        nce_num_neg=3,
        nce_use_all_pos=True,

        lane_pos_embed=dict(
            type='PositionEmbeddingSine',
            input_channel=2*2,
            out_channel=256,
            embed_dims=128,
            temperature=10000,
            normalize=True,
            pc_range=point_cloud_range,
            pt_dim=2,
        )
    ),
    lcte_head=dict(
        type='CustomTopoLTHead',
        add_pos=True,
        pc_range=point_cloud_range,
        with_lcdv=True,

        nce_loss_weight=0.1,
        nce_num_pos=1,
        nce_num_neg=3,
        nce_use_all_pos=True,

        pos_embed2=dict(
            type='PositionEmbeddingSine',
            input_channel=2*2,
            embed_dims=64,
            out_channel=128,
        ),
    ),
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=10,
)

optimizer = dict(
    type='AdamW',
    lr=2e-4,
    paramwise_cfg=dict(
            custom_keys={
                'img_backbone': dict(lr_mult=0.2),
            }),
    weight_decay=1e-2)

optimizer_config = dict(
    type='CustomFp16OptimizerHook',
    loss_scale='dynamic',
    grad_clip=dict(max_norm=35, norm_type=2),
    grad_clip_dict=dict(
        lc_head=dict(max_norm=35, norm_type=2),
        te_head=dict(max_norm=0.1, norm_type=2),
    )
)