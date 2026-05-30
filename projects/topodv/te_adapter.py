import torch
import torch.nn as nn
import torch.nn.functional as F

class TrafficElementAdapter(nn.Module):
    def __init__(self, input_channels, output_channels):
        """
        Adapter to transform ResNet50 output features for traffic element detection.
        
        Args:
        - input_channels: Number of input channels from ResNet50 output (e.g., 2048 for ResNet50 final layer)
        - output_channels: Number of output channels for the traffic element detection branch
        """
        super(TrafficElementAdapter, self).__init__()
        
        # Dimensionality reduction or transformation of input features
        self.conv1 = nn.Conv2d(in_channels=input_channels, out_channels=512, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(512)
        self.relu = nn.ReLU(inplace=True)
        
        # Additional transformation layers if needed
        self.conv2 = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(256)
        
        # Final transformation to match the output space of the traffic element detection branch
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=output_channels, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(output_channels)
        
    def forward(self, x):
        # Apply transformations
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        
        return x


# Channel Attention Module (CA)
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


# Spatial Attention Module (SA)
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)



class DilateNaive(nn.Module):
    def __init__(self, inc, outc, num_scales=4,
                 dilations=(1, 2, 5, 9),
                 merge=True, fpn=False,
                 target_shape=None,
                 one_layer_before=False):
        super().__init__()
        self.dilations = dilations
        self.num_scales = num_scales
        if not isinstance(inc, (tuple, list)):
            inc = [inc for _ in range(num_scales)]
        self.inc = inc
        self.outc = outc
        self.merge = merge
        self.fpn = fpn
        self.target_shape = target_shape
        self.layers = nn.ModuleList()
        for i in range(num_scales):
            layers = []
            if one_layer_before:
                layers.extend([
                    nn.Conv2d(inc[i], outc, kernel_size=1, bias=False),
                    nn.BatchNorm2d(outc),
                    nn.ReLU(True)
                ])
            for j in range(len(dilations[:-i])):
                d = dilations[j]
                layers.append(nn.Sequential(
                    nn.Conv2d(inc[i] if j == 0 and not one_layer_before else outc, outc,
                              kernel_size=1 if d == 1 else 3,
                              stride=1,
                              padding=0 if d == 1 else d,
                              dilation=d,
                              bias=False),
                    nn.BatchNorm2d(outc),
                    nn.ReLU(True)))
            self.layers.append(nn.Sequential(*layers))
        if self.merge:
            self.final_layer = nn.Sequential(
                nn.Conv2d(outc, outc, 3, 1, padding=1, bias=False),
                nn.BatchNorm2d(outc),
                nn.ReLU(True),
                nn.Conv2d(outc, outc, 1))

    def forward(self, x, **kwargs):
        assert len(kwargs) == 0, 'just make sure, feel free to remove this assert if you know what you are doing'
        outs = []

        for i in range(self.num_scales - 1, -1, -1):
            if self.fpn and i < self.num_scales - 1:
                tmp = self.layers[i](x[i] + F.interpolate(
                    x[i + 1], x[i].shape[2:],
                    mode='bilinear', align_corners=True))
            else:
                tmp = self.layers[i](x[i])

            if self.target_shape is None:
                if i > 0 and self.merge:
                    tmp = F.interpolate(tmp, x[0].shape[2:],
                        mode='bilinear', align_corners=True)
            else:
                tmp = F.interpolate(tmp, self.target_shape,
                        mode='bilinear', align_corners=True)
            outs.append(tmp)
        if self.merge:
            out = torch.sum(torch.stack(outs, dim=-1), dim=-1)
            out = self.final_layer(out)
            
            return out
        else:
            return outs


def build_ms2one(config):
    t = config.pop('type')
    # if t == 'Naive':
    #     return Naive(**config)
    if t == 'DilateNaive':
        return DilateNaive(**config)
    else:
        raise ValueError(f'Unknown ms2one type: {t}')
    # elif t == 'MSTextGuide':
    #     return MSTextGuide(**config)


# Adapter with Channel and Spatial Attention
class TrafficElementAdapterCBAM(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
        mid_channels=256,
        with_cattn=True,
        with_sattn=False,
        ms2one=None,
    ):
        """
        Adapter to transform ResNet50 output features with channel and spatial attention.
        
        Args:
        - input_channels: Number of input channels from ResNet50 output (e.g., 2048 for ResNet50 final layer)
        - output_channels: Number of output channels for the traffic element detection branch
        """
        super().__init__()
        
        # Dimensionality reduction or transformation of input features
        self.conv1 = nn.Conv2d(in_channels=input_channels, out_channels=mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)

        self.with_cattn = with_cattn
        self.with_sattn = with_sattn
        
        if self.with_cattn:
            self.channel_attention = ChannelAttention(mid_channels)
        
        if self.with_sattn:
            self.spatial_attention = SpatialAttention()
        
        # Additional transformation layers if needed
        self.conv2 = nn.Conv2d(in_channels=mid_channels, out_channels=256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(256)
        
        # Final transformation to match the output space of the traffic element detection branch
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=output_channels, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(output_channels)

        if ms2one is not None:
            self.ms2one = build_ms2one(ms2one)
        
    def forward(self, x):
        res = x

        # Apply initial conv, bn, relu layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x) + res

        res = x
        
        if self.with_cattn:
            x = self.channel_attention(x)

        if self.with_sattn:
            x = self.spatial_attention(x)

        # Additional transformations
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x) + res
        
        # Final transformation
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        
        return x


class MSAdapter(nn.Module):
    def __init__(
        self,
        adapter_cls,
        in_channels,
        out_channels,
        mid_channels=256,
        with_cattn=True,
        with_sattn=False,
        ms2one=None,
        ):
        super().__init__()

        assert adapter_cls in ['TrafficElementAdapter', 'TrafficElementAdapterCBAM']

        adap_cls = eval(adapter_cls)
        if isinstance(mid_channels, int):
            mid_channels = [mid_channels] * len(out_channels)

        self.adapters = nn.ModuleList([
            adap_cls(in_c, out_c, mid_c, with_cattn, with_sattn)
            for in_c, out_c, mid_c in zip(in_channels, out_channels, mid_channels)
        ])

        if ms2one is not None:
            self.ms2one = build_ms2one(ms2one)
        else:
            self.ms2one = None
    
    def forward(self, xs):
        assert len(xs) == len(self.adapters)

        xs = [adapter(x) for adapter, x in zip(self.adapters, xs)]

        if self.ms2one is not None:
            xs = [self.ms2one(xs)]

        return xs


# def build_te_adapter(**args):
    # ada_cls = eval(args.pop('type', 'TrafficElementAdapterCBAM'))

    # in_cs, out_cs = args.pop('in_channels'), args.pop('out_channels')

    # if isinstance(in_cs, int) and isinstance(out_cs, int):
    #     return ada_cls(in_channels=in_cs, out_channels=out_cs, **args)
    # else:
    #     return [ada_cls(in_c, out_c, **args) for in_c, out_c in zip(in_cs, out_cs)]
