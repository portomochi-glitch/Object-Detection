custom_hooks = [
    dict(interval=50, type='mmdet.CheckInvalidLossHook'),
    dict(
        switch_epoch=57,
        switch_pipeline=[
            dict(type='mmdet.LoadImageFromFile'),
            dict(
                box_type='qbox', type='mmdet.LoadAnnotations', with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='ConvertBoxType'),
            dict(keep_ratio=True, scale=(
                512,
                512,
            ), type='mmdet.Resize'),
            dict(
                direction=[
                    'horizontal',
                    'vertical',
                    'diagonal',
                ],
                prob=0.75,
                type='mmdet.RandomFlip'),
            dict(
                cfg=dict(
                    alias=dict(p=0.15),
                    ambiguity=dict(p=0.15),
                    blur=dict(p=0.3, sigma=[
                        0.3,
                        1.2,
                    ]),
                    contrast=dict(p=0.4, range=[
                        0.8,
                        1.25,
                    ]),
                    db_range=50.0,
                    enabled=True,
                    gain_db=dict(p=0.5, range=[
                        -4.0,
                        4.0,
                    ]),
                    gamma=dict(p=0.3, range=[
                        0.75,
                        1.35,
                    ]),
                    jpeg=dict(p=0.2, quality=[
                        60,
                        95,
                    ]),
                    noise_floor=dict(cnr_db=[
                        3.0,
                        15.0,
                    ], p=0.2),
                    sidelobes=dict(p=0.3),
                    speckle=dict(looks=[
                        1.0,
                        4.0,
                    ], p=0.3)),
                type='SarPhotometricMM'),
            dict(
                pad_val=dict(img=(
                    0,
                    0,
                    0,
                )),
                size=(
                    512,
                    512,
                ),
                type='mmdet.Pad'),
            dict(type='mmdet.PackDetInputs'),
        ],
        type='mmdet.PipelineSwitchHook'),
]
default_hooks = dict(
    checkpoint=dict(
        interval=1,
        max_keep_ckpts=2,
        rule='greater',
        save_best='dota/mAP',
        save_last=True,
        type='CheckpointHook'),
    logger=dict(interval=50, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))
default_scope = 'mmrotate'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
load_from = 'https://download.openmmlab.com/mmrotate/v1.0/rotated_rtmdet/rotated_rtmdet_s-3x-dota/rotated_rtmdet_s-3x-dota-11f6ccf5.pth'
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
model = dict(
    backbone=dict(
        act_cfg=dict(type='SiLU'),
        arch='P5',
        channel_attention=True,
        deepen_factor=0.33,
        expand_ratio=0.5,
        norm_cfg=dict(type='BN'),
        type='mmdet.CSPNeXt',
        widen_factor=0.5),
    bbox_head=dict(
        act_cfg=dict(type='SiLU'),
        anchor_generator=dict(
            offset=0, strides=[
                8,
                16,
                32,
            ], type='mmdet.MlvlPointGenerator'),
        angle_version='le90',
        bbox_coder=dict(angle_version='le90', type='DistanceAnglePointCoder'),
        exp_on_reg=True,
        feat_channels=128,
        in_channels=128,
        loss_angle=None,
        loss_bbox=dict(loss_weight=2.0, mode='linear', type='RotatedIoULoss'),
        loss_cls=dict(
            beta=2.0,
            loss_weight=1.0,
            type='mmdet.QualityFocalLoss',
            use_sigmoid=True),
        norm_cfg=dict(type='BN'),
        num_classes=1,
        pred_kernel_size=1,
        scale_angle=False,
        share_conv=True,
        stacked_convs=2,
        type='RotatedRTMDetSepBNHead',
        use_hbbox_loss=False,
        with_objectness=False),
    data_preprocessor=dict(
        batch_augments=None,
        bgr_to_rgb=False,
        boxtype2tensor=False,
        mean=[
            103.53,
            116.28,
            123.675,
        ],
        std=[
            57.375,
            57.12,
            58.395,
        ],
        type='mmdet.DetDataPreprocessor'),
    neck=dict(
        act_cfg=dict(type='SiLU'),
        expand_ratio=0.5,
        in_channels=[
            128,
            256,
            512,
        ],
        norm_cfg=dict(type='BN'),
        num_csp_blocks=1,
        out_channels=128,
        type='mmdet.CSPNeXtPAFPN'),
    test_cfg=dict(
        max_per_img=1000,
        min_bbox_size=0,
        nms=dict(iou_threshold=0.1, type='nms_rotated'),
        nms_pre=2000,
        score_thr=0.01),
    train_cfg=dict(
        allowed_border=-1,
        assigner=dict(
            iou_calculator=dict(type='RBboxOverlaps2D'),
            topk=13,
            type='mmdet.DynamicSoftLabelAssigner'),
        debug=False,
        pos_weight=-1),
    type='mmdet.RTMDet')
optim_wrapper = dict(
    clip_grad=dict(max_norm=35.0, norm_type=2),
    optimizer=dict(lr=0.002, type='AdamW', weight_decay=0.05),
    paramwise_cfg=dict(
        bias_decay_mult=0, bypass_duplicate=True, norm_decay_mult=0),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0, by_epoch=False, end=500, start_factor=1e-05, type='LinearLR'),
    dict(
        T_max=36,
        begin=36,
        by_epoch=True,
        convert_to_iter_based=True,
        end=72,
        eta_min=0.0001,
        type='CosineAnnealingLR'),
]
resume = False
test_cfg = None
test_dataloader = None
test_evaluator = None
test_pipeline_sarvd = [
    dict(type='mmdet.LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        512,
        512,
    ), type='mmdet.Resize'),
    dict(pad_val=dict(img=(
        0,
        0,
        0,
    )), size=(
        512,
        512,
    ), type='mmdet.Pad'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='mmdet.PackDetInputs'),
]
train_cfg = dict(max_epochs=72, type='EpochBasedTrainLoop', val_interval=6)
train_dataloader = dict(
    batch_sampler=None,
    batch_size=16,
    dataset=dict(
        ann_file='train/annfiles/',
        data_prefix=dict(img_path='train/images/'),
        data_root='/content/data/processed/sived_scene_robust/mmrotate',
        filter_cfg=dict(filter_empty_gt=True),
        img_suffix='png',
        metainfo=dict(classes=('vehicle', )),
        pipeline=[
            dict(type='mmdet.LoadImageFromFile'),
            dict(
                box_type='qbox', type='mmdet.LoadAnnotations', with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='ConvertBoxType'),
            dict(
                img_scale=(
                    512,
                    512,
                ),
                max_cached_images=20,
                pad_val=0.0,
                random_pop=False,
                type='mmdet.CachedMosaic'),
            dict(
                keep_ratio=True,
                ratio_range=(
                    0.75,
                    1.25,
                ),
                resize_type='mmdet.Resize',
                scale=(
                    1024,
                    1024,
                ),
                type='mmdet.RandomResize'),
            dict(angle_range=10, prob=0.5, type='RandomRotate'),
            dict(crop_size=(
                512,
                512,
            ), type='mmdet.RandomCrop'),
            dict(
                keep_empty=False,
                min_gt_bbox_wh=(
                    2.0,
                    2.0,
                ),
                type='mmdet.FilterAnnotations'),
            dict(
                direction=[
                    'horizontal',
                    'vertical',
                    'diagonal',
                ],
                prob=0.75,
                type='mmdet.RandomFlip'),
            dict(
                cfg=dict(
                    alias=dict(p=0.15),
                    ambiguity=dict(p=0.15),
                    blur=dict(p=0.3, sigma=[
                        0.3,
                        1.2,
                    ]),
                    contrast=dict(p=0.4, range=[
                        0.8,
                        1.25,
                    ]),
                    db_range=50.0,
                    enabled=True,
                    gain_db=dict(p=0.5, range=[
                        -4.0,
                        4.0,
                    ]),
                    gamma=dict(p=0.3, range=[
                        0.75,
                        1.35,
                    ]),
                    jpeg=dict(p=0.2, quality=[
                        60,
                        95,
                    ]),
                    noise_floor=dict(cnr_db=[
                        3.0,
                        15.0,
                    ], p=0.2),
                    sidelobes=dict(p=0.3),
                    speckle=dict(looks=[
                        1.0,
                        4.0,
                    ], p=0.3)),
                type='SarPhotometricMM'),
            dict(
                pad_val=dict(img=(
                    0,
                    0,
                    0,
                )),
                size=(
                    512,
                    512,
                ),
                type='mmdet.Pad'),
            dict(type='mmdet.PackDetInputs'),
        ],
        test_mode=False,
        type='DOTADataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='val/annfiles/',
        data_prefix=dict(img_path='val/images/'),
        data_root='/content/data/processed/sived_scene_robust/mmrotate',
        filter_cfg=dict(filter_empty_gt=False),
        img_suffix='png',
        metainfo=dict(classes=('vehicle', )),
        pipeline=[
            dict(type='mmdet.LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                512,
                512,
            ), type='mmdet.Resize'),
            dict(
                box_type='qbox', type='mmdet.LoadAnnotations', with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='ConvertBoxType'),
            dict(
                pad_val=dict(img=(
                    0,
                    0,
                    0,
                )),
                size=(
                    512,
                    512,
                ),
                type='mmdet.Pad'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='mmdet.PackDetInputs'),
        ],
        test_mode=True,
        type='DOTADataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(metric='mAP', type='DOTAMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='RotLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = '/content/drive/MyDrive/sarvd_runs/scene_robust/mmrotate/rtmdet_r_s_ft'
