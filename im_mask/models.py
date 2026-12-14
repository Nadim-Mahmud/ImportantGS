import torch
import torch.nn as nn

def fc(in_c, out_c):
    fc = nn.Sequential(
        nn.Linear(in_c, out_c),
        # nn.BatchNorm2d(out_c),
        nn.LeakyReLU(inplace = True)
    )
    return fc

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

class Generator_256_view2mask(nn.Module):
    def __init__(self):
        super(Generator_256_view2mask, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 512, 4, 1, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=False), # 1x256x256
#             nn.Sigmoid()
            nn.Softplus() # make the output in range [0, +inf]
        )

    def forward(self, input):
        return self.main(input)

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

class IMNet_total(nn.Module):
    def __init__(self, pattern, mean_value, min_value):
        super(IMNet_total, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
        self.encoder = IMNet_encoder()
        self.decoder = IMNet_decoder()

    def forward(self, inputs):
        im = self.encoder(inputs)  # bx1x128x128
        # Normalize importance map
        im = torch.clamp(im, min=0.0)  # bx1x128x128
        m = torch.mean(im, dim=[2, 3], keepdim=True)  # bx1x1x1
        m = torch.clamp(m, min=1e-7)  # bx1x1x1
        im = self.min_value + im * ((self.mean_value - self.min_value) / m)  # bx1x128x128
        im = torch.sigmoid((im - self.pattern) * 50)  # bx1x128x128
        # Get the partially rendered image through filttering on importance mask
        pr = (inputs + 1) * im - 1  # bx3x128x128
        predict = self.decoder(pr)  # bx3x128x128
        return predict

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

class MyWNet_norm(nn.Module):
    def __init__(self):
        super(MyWNet_norm, self).__init__()
        self.Unet_1 = MyUNet_norm()
        self.Unet_2 = MyUNet_norm()

    def forward(self, image):
        image = self.Unet_1(image)
        image = self.Unet_2(image)
        
        return image

class IMNet_end2end(nn.Module):
    def __init__(self, pattern, mean_value, min_value):
        super(IMNet_end2end, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
        self.generator = Generator_256_view2mask() # 1x9x1x1 -> 1x1x256x256
        self.encoder = IMNet_encoder() # not used
        self.decoder = IMNet_decoder() # 1x3x256x256 -> 1x3x256x256
        self.rnn = MyUNet_norm() # 1x3x512x512 -> 1x3x512x512

    def forward(self, inputs_view, inputs_shrink_image):
        batch_size, a, b, c = inputs_view.size()
        
        # Inference generator network for im
        im = self.generator(inputs_view) # bx1x256x256
        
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
        
        # upscale the image from bx3x256x256 to bx3x512x512, file the new positions as -1
        pr_upscale = torch.full((batch_size, 3, 512, 512), -1.0, device=inputs_view.device, dtype=inputs_view.dtype)
        pr_upscale[:, :, ::2, ::2] = pr_full
        
        # inference the RNN for final result
        predict = self.rnn(pr_upscale)
        
        return predict
#         return pr_full, predict
        
        
class Generator_256_view2mask_2(nn.Module):
    def __init__(self):
        super(Generator_256_view2mask_2, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 512, 4, 1, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 3, 4, 2, 1, bias=False), # 3x256x256
            nn.Tanh()
#             nn.Softplus() # make the output in range [0, +inf]
        )

    def forward(self, input):
        return self.main(input)        
        
class IMNet_end2end_2(nn.Module):
    def __init__(self, pattern, mean_value, min_value):
        super(IMNet_end2end_2, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
        self.generator = Generator_256_view2mask_2() # 1x9x1x1 -> 1x3x256x256
        self.encoder = IMNet_encoder() # 1x1x256x256
        self.decoder = IMNet_decoder() # 1x3x256x256 -> 1x3x256x256
        self.rnn = MyUNet_norm() # 1x3x512x512 -> 1x3x512x512

    def forward(self, inputs_view, inputs_shrink_image):
        batch_size, a, b, c = inputs_view.size()
        
        # Inference generator network for im
        im = self.generator(inputs_view) # bx3x256x256
        im = self.encoder(im) # bx1x256x256
        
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
        
        # upscale the image from bx3x256x256 to bx3x512x512, file the new positions as -1
        pr_upscale = torch.full((batch_size, 3, 512, 512), -1.0, device=inputs_view.device, dtype=inputs_view.dtype)
        pr_upscale[:, :, ::2, ::2] = pr_full
        
        # inference the RNN for final result
        predict = self.rnn(pr_upscale)
        
        return predict

class IMNet_end2end_3(nn.Module):
    def __init__(self, pattern, mean_value, min_value):
        super(IMNet_end2end_3, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
#         self.generator = Generator_256_view2mask_2() # 1x9x1x1 -> 1x3x256x256
        self.encoder = IMNet_encoder() # 1x1x256x256
        self.decoder = IMNet_decoder() # 1x3x256x256 -> 1x3x256x256
        self.rnn = MyUNet_norm() # 1x3x512x512 -> 1x3x512x512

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
        
        # upscale the image from bx3x256x256 to bx3x512x512, file the new positions as -1
        pr_upscale = torch.full((batch_size, 3, 512, 512), -1.0, device=inputs_shrink_image.device, dtype=inputs_shrink_image.dtype)
        pr_upscale[:, :, ::2, ::2] = pr_full
        
        # inference the RNN for final result
        predict = self.rnn(pr_upscale)
        
#         return predict
        return pr_full, predict

class IMNet_end2end_3_foveated(nn.Module):
    def __init__(self, pattern, mean_value, min_value, mapping):
        super(IMNet_end2end_3_foveated, self).__init__()
        self.pattern = pattern
        self.mean_value = mean_value
        self.min_value = min_value
        self.mapping = mapping
#         self.generator = Generator_256_view2mask_2() # 1x9x1x1 -> 1x3x256x256
        self.encoder = IMNet_encoder() # 1x1x256x256
        self.decoder = IMNet_decoder() # 1x3x256x256 -> 1x3x256x256
        self.rnn = MyWNet_norm() # 1x3x512x512 -> 1x3x512x512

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
        
        # upscale the image from bx3x256x256 to bx3x512x512, file the new positions as -1
        mapping_b = self.mapping.repeat(batch_size, 1, 1, 1) # bx512x512x2
#         print("mapping_b shape", mapping_b.shape)
        pr_upscale = nn.functional.grid_sample(pr_full, mapping_b, padding_mode="zeros", align_corners=True) # bx3x512x512
#         print("pr_upscale shape", pr_upscale.shape)
        out_of_bound_mask = (self.mapping[:, :, :, 0] < -1) | (self.mapping[:, :, :, 0] > 1) | (self.mapping[:, :, :, 1] < -1) | (self.mapping[:, :, :, 1] > 1) # 1x512x512
        out_of_bound_mask = out_of_bound_mask.squeeze(0) # 512x512
#         print("out_of_bound_mask shape", out_of_bound_mask.shape)
        pr_upscale[:, :, out_of_bound_mask] = -1
#         pr_upscale = torch.full((batch_size, 3, 512, 512), -1.0, device=inputs_shrink_image.device, dtype=inputs_shrink_image.dtype)
#         pr_upscale[:, :, ::2, ::2] = pr_full
        
        # inference the RNN for final result
        predict = self.rnn(pr_upscale)
        
#         return predict
        return pr_full, predict

class Generator_256_view2mask_3(nn.Module):
    def __init__(self):
        super(Generator_256_view2mask_3, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 512, 4, 1, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=False), # 1x256x256
            nn.Sigmoid()
#             nn.Softplus() # make the output in range [0, +inf]
        )

    def forward(self, input):
        return self.main(input)
    
class Generator_256_view2mask_3_large(nn.Module):
    def __init__(self):
        super(Generator_256_view2mask_3_large, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 1024, 2, 1, 0, bias=False), # 1024x2x2
            nn.BatchNorm2d(1024),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(1024, 512, 2, 2, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=False), # 1x256x256
            nn.Sigmoid()
#             nn.Softplus() # make the output in range [0, +inf]
        )

    def forward(self, input):
        return self.main(input)

class Generator_256_view2mask_3_large_tanh(nn.Module):
    def __init__(self):
        super(Generator_256_view2mask_3_large_tanh, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 1024, 2, 1, 0, bias=False), # 1024x2x2
            nn.BatchNorm2d(1024),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(1024, 512, 2, 2, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=False), # 1x256x256
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)


class Generator_256(nn.Module):
    def __init__(self):
        super(Generator_256, self).__init__()
        self.main = nn.Sequential( # input 9x1x1
            nn.ConvTranspose2d(9, 512, 4, 1, 0, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(True),
#             nn.LeakyReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=False), # 1x256x256
#             nn.BatchNorm2d(3),
#             nn.ReLU(True),
#             nn.Conv2d(3, 3, kernel_size=33, stride=1, padding=0), # Output: (3, 224, 224)
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)

class Discriminator_256(nn.Module):
    def __init__(self):
        super(Discriminator_256, self).__init__()
        self.main = nn.Sequential( # input 1x256x256
            nn.Conv2d(1, 16, 4, 2, 1, bias=False), # 16x128x128
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(16, 32, 4, 2, 1, bias=False), # 32x64x64
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False), # 64x32x32
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), # 128x16x16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False), # 256x8x8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False), # 512x4x4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
#             nn.LeakyReLU(True),
            nn.Conv2d(512, 1, 4, 1, 0, bias=False), # 1x1x1
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input)
        
        
        
        
        
        
        