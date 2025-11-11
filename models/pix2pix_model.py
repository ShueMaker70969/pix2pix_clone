import torch
from .base_model import BaseModel
from . import networks
from transformers import CLIPTokenizer, CLIPTextConfig, CLIPTextModel
try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    raise ImportError("Please install safetensors for loading CLIP model weights.")


class Pix2PixModel(BaseModel):
    """ Pix2pix model with text-conditioned cross-attention. """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(norm="batch", netG="unet_256", dataset_mode="aligned")
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode="vanilla")
            parser.add_argument("--lambda_L1", type=float, default=100.0, help="weight for L1 loss")
        # Add option for CLIP model path if needed
        parser.add_argument("--clip_weights_path", type=str, default="model.safetensors",
                            help="Path to fine-tuned CLIP text encoder weights (safetensors).")
        parser.add_argument("--clip_config_path", type=str, default="config.json",
                            help="Path to CLIP text encoder config.")
        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        self.loss_names = ["G_GAN", "G_L1", "D_real", "D_fake"]
        self.visual_names = ["real_A", "fake_B", "real_B"]
        self.device = opt.device
        if self.isTrain:
            self.model_names = ["G", "D"]
        else:
            self.model_names = ["G"]
        # Initialize Generator and Discriminator
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf,
                                      opt.netG, opt.norm, not opt.no_dropout,
                                      opt.init_type, opt.init_gain)
        if self.isTrain:
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf,
                                          opt.netD, opt.n_layers_D, opt.norm,
                                          opt.init_type, opt.init_gain)
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr,
                                                betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr,
                                                betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
        # Load CLIP text encoder
        clip_config = CLIPTextConfig.from_json_file(opt.clip_config_path)
        self.clip_model = CLIPTextModel(clip_config).to(self.device)
        state_dict = load_safetensors(opt.clip_weights_path)
        self.clip_model.load_state_dict(state_dict)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        # Identify innermost U-Net block for cross-attn
        block = self.netG.model
        while hasattr(block, 'submodule') and block.submodule is not None:
            block = block.submodule
        self.innermost = block  # instance of UnetSkipConnectionBlock

    def set_input(self, input):
        AtoB = self.opt.direction == "AtoB"
        self.real_A = input["A" if AtoB else "B"].to(self.device)
        self.real_B = input["B" if AtoB else "A"].to(self.device)
        self.image_paths = input["A_paths" if AtoB else "B_paths"]
        self.captions = input.get("caption", None)  # list of caption strings

    def forward(self):
        """Run forward pass; called by optimize_parameters."""
        # Encode captions to embeddings if provided
        if self.captions is not None:
            # Tokenize (batch of captions)
            inputs = self.clip_tokenizer(
                self.captions,
                padding=True,  # バッチで長さ揃える
                truncation=True,  # 長すぎるものはカット
                max_length=self.clip_tokenizer.model_max_length,  # たいてい 77
                return_tensors="pt",
            )
            for k in inputs:
                inputs[k] = inputs[k].to(self.device)
            outputs = self.clip_model(**inputs)
            # last_hidden_state: [batch, seq_len, hidden]
            text_emb = outputs.last_hidden_state  # float32
            # Permute to (seq_len, batch, hidden) for MultiheadAttention
            text_emb = text_emb.permute(1, 0, 2)
            self.innermost.text_embed = text_emb
        else:
            # No captions: ensure no leftover
            self.innermost.text_embed = None
        # Generate image
        self.fake_B = self.netG(self.real_A)

    def backward_D(self):
        fake_AB = torch.cat((self.real_A, self.fake_B.detach()), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()

    def backward_G(self):
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1
        self.loss_G = self.loss_G_GAN + self.loss_G_L1
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()                # compute fake images
        # update D
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()
        # update G
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()