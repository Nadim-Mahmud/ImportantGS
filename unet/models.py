import torch
import torch.nn as nn

def double_conv(in_c, out_c):
    conv = nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(inplace = True),
        nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(inplace = True)
    )
    return conv

class IMNet_encoder(nn.Module):
    def __init__(self):
        super(IMNet_encoder, self).__init__()

        self.max_pool_2x2 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.down_conv_1 = double_conv(3, 64)
        self.down_conv_2 = double_conv(64, 128)
        self.down_conv_3 = double_conv(128, 256)
        self.down_conv_4 = double_conv(256, 512)
        self.down_conv_5 = double_conv(512, 1024)

        self.up_trans_1 = nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=2, stride=2)
        self.up_conv_1 = double_conv(1024, 512)
        self.up_trans_2 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=2, stride=2)
        self.up_conv_2 = double_conv(512, 256)
        self.up_trans_3 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=2, stride=2)
        self.up_conv_3 = double_conv(256, 128)
        self.up_trans_4 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.up_conv_4 = double_conv(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=1, kernel_size=1)
        self.tanh = nn.Tanh()
        self.softplus = nn.Softplus()

    def forward(self, image):
        x1 = self.down_conv_1(image) # 64x128x128
        x2 = self.max_pool_2x2(x1)   # 64x64x64
        x3 = self.down_conv_2(x2)    # 128x64x64
        x4 = self.max_pool_2x2(x3)   # 128x32x32
        x5 = self.down_conv_3(x4)    # 256x32x32
        x6 = self.max_pool_2x2(x5)   # 256x16x16
        x7 = self.down_conv_4(x6)    # 512x16x16
        x8 = self.max_pool_2x2(x7)   # 512x8x8
        x9 = self.down_conv_5(x8)    # 1024x8x8

        x = self.up_trans_1(x9)      # 512x16x16
        # print(x.shape)
        x = torch.cat([x7, x], 1)    # 1024x16x16
        # print(x.shape)
        x = self.up_conv_1(x)        # 512x16x16
        # print(x.shape)
        x = self.up_trans_2(x)       # 256x32x32
        x = torch.cat([x5, x], 1)    # 512x32x32
        x = self.up_conv_2(x)        # 256x32x32
        x = self.up_trans_3(x)       # 128x64x64
        x = torch.cat([x3, x], 1)    # 256x64x64
        x = self.up_conv_3(x)        # 128x64x64
        x = self.up_trans_4(x)       # 64x128x128
        x = torch.cat([x1, x], 1)    # 128x128x128
        x = self.up_conv_4(x)        # 64x128x128

        x = self.out(x)              # 1x256x256
#         x = self.tanh(x)             # constrain range in [-1, 1]
        x = self.softplus(x)         # in range [0, +inf]

        # print(x.size())
        return x

class IMNet_decoder(nn.Module):
    def __init__(self):
        super(IMNet_decoder, self).__init__()

        self.max_pool_2x2 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.down_conv_1 = double_conv(3, 64)
        self.down_conv_2 = double_conv(64, 128)
        self.down_conv_3 = double_conv(128, 256)
        self.down_conv_4 = double_conv(256, 512)
        self.down_conv_5 = double_conv(512, 1024)

        self.up_trans_1 = nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=2, stride=2)
        self.up_conv_1 = double_conv(1024, 512)
        self.up_trans_2 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=2, stride=2)
        self.up_conv_2 = double_conv(512, 256)
        self.up_trans_3 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=2, stride=2)
        self.up_conv_3 = double_conv(256, 128)
        self.up_trans_4 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.up_conv_4 = double_conv(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)
        self.tanh = nn.Tanh()
        self.softplus = nn.Softplus()

    def forward(self, image):
        x1 = self.down_conv_1(image) # 64x128x128
        x2 = self.max_pool_2x2(x1)   # 64x64x64
        x3 = self.down_conv_2(x2)    # 128x64x64
        x4 = self.max_pool_2x2(x3)   # 128x32x32
        x5 = self.down_conv_3(x4)    # 256x32x32
        x6 = self.max_pool_2x2(x5)   # 256x16x16
        x7 = self.down_conv_4(x6)    # 512x16x16
        x8 = self.max_pool_2x2(x7)   # 512x8x8
        x9 = self.down_conv_5(x8)    # 1024x8x8

        x = self.up_trans_1(x9)      # 512x16x16
        # print(x.shape)
        x = torch.cat([x7, x], 1)    # 1024x16x16
        # print(x.shape)
        x = self.up_conv_1(x)        # 512x16x16
        # print(x.shape)
        x = self.up_trans_2(x)       # 256x32x32
        x = torch.cat([x5, x], 1)    # 512x32x32
        x = self.up_conv_2(x)        # 256x32x32
        x = self.up_trans_3(x)       # 128x64x64
        x = torch.cat([x3, x], 1)    # 256x64x64
        x = self.up_conv_3(x)        # 128x64x64
        x = self.up_trans_4(x)       # 64x128x128
        x = torch.cat([x1, x], 1)    # 128x128x128
        x = self.up_conv_4(x)        # 64x128x128

        x = self.out(x)              # 3x256x256
        x = self.tanh(x)             # constrain range in [-1, 1]
#         x = self.softplus(x)         # in range [0, +inf]

        # print(x.size())
        return x

class MyUNet_norm(nn.Module):
    def __init__(self):
        super(MyUNet_norm, self).__init__()

        self.max_pool_2x2 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.down_conv_1 = double_conv(3, 64)
        self.down_conv_2 = double_conv(64, 128)
        self.down_conv_3 = double_conv(128, 256)
        self.down_conv_4 = double_conv(256, 512)
        self.down_conv_5 = double_conv(512, 1024)

        self.up_trans_1 = nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=2, stride=2)
        self.up_conv_1 = double_conv(1024, 512)
        self.up_trans_2 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=2, stride=2)
        self.up_conv_2 = double_conv(512, 256)
        self.up_trans_3 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=2, stride=2)
        self.up_conv_3 = double_conv(256, 128)
        self.up_trans_4 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.up_conv_4 = double_conv(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, image):
        x1 = self.down_conv_1(image) # 64x256x256
        x2 = self.max_pool_2x2(x1)   # 64x128x128
        x3 = self.down_conv_2(x2)    # 128x128x128
        x4 = self.max_pool_2x2(x3)   # 128x64x64
        x5 = self.down_conv_3(x4)    # 256x64x64
        x6 = self.max_pool_2x2(x5)   # 256x32x32
        x7 = self.down_conv_4(x6)    # 512x32x32
        x8 = self.max_pool_2x2(x7)   # 512x16x16
        x9 = self.down_conv_5(x8)    # 1024x16x16

        x = self.up_trans_1(x9)      # 512x32x32
        # print(x.shape)
        x = torch.cat([x7, x], 1)    # 1024x32x32
        # print(x.shape)
        x = self.up_conv_1(x)        # 512x32x32
        # print(x.shape)
        x = self.up_trans_2(x)       # 256x64x64
        x = torch.cat([x5, x], 1)    # 512x64x64
        x = self.up_conv_2(x)        # 256x64x64
        x = self.up_trans_3(x)       # 128x128x128
        x = torch.cat([x3, x], 1)    # 256x128x128
        x = self.up_conv_3(x)        # 128x128x128
        x = self.up_trans_4(x)       # 64x256x256
        x = torch.cat([x1, x], 1)    # 128x256x256
        x = self.up_conv_4(x)        # 64x256x256

        x = self.out(x)              # 3x256x256
        x = self.tanh(x)             # constrain range in [-1, 1]

        # print(x.size())
        return x

class res_conv(nn.Module):
    """Two 3x3 convs with a residual skip. GroupNorm keeps activations bounded
    (without it, features grew to ~1e3 and the output collapsed to all -1)."""
    def __init__(self, in_c, out_c):
        super(res_conv, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, out_c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, out_c),
        )
        self.skip = nn.Identity() if in_c == out_c else nn.Conv2d(in_c, out_c, kernel_size=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class up_conv(nn.Module):
    """Bilinear upsample + 3x3 conv (avoids ConvTranspose checkerboard artifacts)."""
    def __init__(self, in_c, out_c):
        super(up_conv, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class EnhanceUNet(nn.Module):
    """Same-resolution image enhancer: bx3xHxW in [-1,1] -> bx3xHxW in [-1,1].
    Same channel widths as MyUNet_norm (64..1024), but predicts a residual on top of the input."""
    def __init__(self):
        super(EnhanceUNet, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_1 = res_conv(3, 64)
        self.down_2 = res_conv(64, 128)
        self.down_3 = res_conv(128, 256)
        self.down_4 = res_conv(256, 512)
        self.down_5 = res_conv(512, 1024)

        self.up_trans_1 = up_conv(1024, 512)
        self.up_1 = res_conv(1024, 512)
        self.up_trans_2 = up_conv(512, 256)
        self.up_2 = res_conv(512, 256)
        self.up_trans_3 = up_conv(256, 128)
        self.up_3 = res_conv(256, 128)
        self.up_trans_4 = up_conv(128, 64)
        self.up_4 = res_conv(128, 64)

        self.out = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1)
        # start as identity mapping: residual = 0 at init
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image):
        x1 = self.down_1(image)              # 64  x H    x W
        x3 = self.down_2(self.pool(x1))      # 128 x H/2  x W/2
        x5 = self.down_3(self.pool(x3))      # 256 x H/4  x W/4
        x7 = self.down_4(self.pool(x5))      # 512 x H/8  x W/8
        x9 = self.down_5(self.pool(x7))      # 1024x H/16 x W/16

        x = self.up_1(torch.cat([x7, self.up_trans_1(x9)], 1))
        x = self.up_2(torch.cat([x5, self.up_trans_2(x)], 1))
        x = self.up_3(torch.cat([x3, self.up_trans_3(x)], 1))
        x = self.up_4(torch.cat([x1, self.up_trans_4(x)], 1))

        # global residual: only learn the correction.
        # No hard clamp while training: clamp has zero gradient outside [-1, 1],
        # so once pixels saturate they can never recover.
        out = image + self.out(x)
        return out if self.training else out.clamp(-1.0, 1.0)


class IMNet_end2end_3(nn.Module):
    def __init__(self, pattern, mean_value, min_value):
        super(IMNet_end2end_3, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
#         self.generator = Generator_256_view2mask_2() # 1x9x1x1 -> 1x3x256x256
        self.encoder = IMNet_encoder() # 1x1x256x256
        self.decoder = IMNet_decoder() # 1x3x256x256 -> 1x3x256x256
        self.rnn = EnhanceUNet() # 1x3x256x256 -> 1x3x256x256 (enhancement, same resolution)

    def forward(self, inputs_shrink_image):
        batch_size, a, b, c = inputs_shrink_image.size()
        
        # Inference generator network for im
#         im = self.generator(inputs_view) # bx3x256x256
        im = self.encoder(inputs_shrink_image) # bx1x256x256
        
        # Normalize im using mean_val and min_val
        im = torch.clamp(im, min=0.0)  # bx1x256x256
        m = torch.mean(im, dim=[2, 3], keepdim=True)  # bx1x1x1
        m = torch.clamp(m, min=1e-7)  # bx1x1x1
        im_norm = self.min_value + im * ((self.mean_value - self.min_value) / m)  # bx1x256x256
        
        # Resampling using pattern
        im_rs = torch.sigmoid((im_norm - self.pattern) * 50)  # bx1x256x256
        
        # Filtering from fully rendered image to get partually rendered (pr) image
        pr = (inputs_shrink_image + 1) * im_rs - 1  # bx3x256x256
        
        # Decode the pr into pr_full
        pr_full = self.decoder(pr) # bx3x256x256
        
        # enhance pr_full at the same resolution for the final result
        predict = self.rnn(pr_full) # bx3x256x256
        
#         return predict
        return pr_full, predict

