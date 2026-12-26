import torch
import torch.nn as nn
import torch.nn.functional as F

# see https://github.com/AUTOMATIC1111/TorchDeepDanbooru for more

    # simplified with Co-Pilot


class DeepDanbooruModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.tags = []

        def conv(i, in_ch, out_ch, kernel=1, stride=1, padding=0, bias=True):
            layer = nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
                bias=bias,
            )
            setattr(self, f"n_Conv_{i}", layer)

        # Initial convolution and pooling
        conv(0, 3, 64, kernel=7, stride=2)
        self.n_MaxPool_0 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Residual bottleneck stages
        # (start_index, blocks, in_channels, bottleneck_channels, out_channels)
        stages = (
            (2,   3,  64,   64,   256),
            (12,  8,  256,  128,  512),
            (37,  20, 512,  256,  1024),
            (101, 19, 1024, 256,  1024),
            (159, 3,  1024, 512,  2048),
            (169, 3,  2048, 1024, 4096),
        )

        # Projection convolutions for stage transitions
        # (index, in_channels, out_channels, stride)
        projections = (
            (1,   64,   256,  1), # 2
            (11,  256,  512,  2), # 12
            (36,  512,  1024, 2), # 37
            (100, 1024, 1024, 2), # 97
            (158, 1024, 2048, 2), # 159
            (168, 2048, 4096, 2), # 169
        )

        def add_block(i, in_ch, mid_ch, out_ch, stride=1):
            conv(i, in_ch, mid_ch)
            conv(i + 1, mid_ch, mid_ch,
                 kernel=3, stride=stride,
                 padding=1 if stride == 1 else 0)
            conv(i + 2, mid_ch, out_ch)

        for start, count, in_ch, mid_ch, out_ch in stages:
            for block_idx in range(count):
                i = start + block_idx * 3

                block_in = in_ch if block_idx == 0 else out_ch
                stride = 2 if block_idx == 0 and start not in (2, 101) else 1

                add_block(i, block_in, mid_ch, out_ch, stride)

        # Additional downsampling block at index 97
        add_block(97, 1024, 256, 1024, stride=2)

        # Residual projection layers
        for i, in_ch, out_ch, stride in projections:
            conv(i, in_ch, out_ch, stride=stride)

        # Classification head
        conv(178, 4096, 9176, bias=False)


    def forward(self, x):
        def conv(i, x):
            return getattr(self, f"n_Conv_{i}")(x)

        def block(x, i, projection=None, downsample=False):
            residual = conv(projection, x) if projection is not None else x

            x = F.relu(conv(i, x), inplace=True)

            if downsample:
                x = F.pad(x, (0, 1, 0, 1))

            x = F.relu(conv(i + 1, x), inplace=True)

            x = conv(i + 2, x)

            return F.relu(x + residual, inplace=True)

        # Stem
        x = x.permute(0, 3, 1, 2)
        x = F.relu(conv(0, F.pad(x, (2, 3, 2, 3))), inplace=True)
        x = self.n_MaxPool_0(F.pad(x, (0, 1, 0, 1), value=float("-inf")))

        # Residual stages
        stages = (
            # (start, end, projection, downsample)
            (2,   11,  1,    False),
            (12,  36,  11,   True),
            (37,  97,  36,   True),
            (97,  100, 100,  True),
            (101, 158, None, False),
            (159, 168, 158,  True),
            (169, 178, 168,  True),
        )

        for start, end, projection, downsample in stages:
            x = block(x, start, projection=projection, downsample=downsample)

            for i in range(start + 3, end, 3):
                x = block(x, i)

        # Classification head
        x = conv(178, x)
        x = x.mean(dim=(2, 3))

        return torch.sigmoid(x)


    def load_state_dict(self, state_dict, **kwargs):
        self.tags = state_dict.get('tags', [])

        super(DeepDanbooruModel, self).load_state_dict({k: v for k, v in state_dict.items() if k != 'tags'})
