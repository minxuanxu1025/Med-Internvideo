from .xbert import BertConfig, BertForMaskedLM, BertLMHeadModel, BertModel
import os
import logging
logger = logging.getLogger(__name__)


import os


def build_bert(model_config, pretrain, checkpoint, encoder_width=None):
    """
    Simplified function to build a BERT encoder with local fallback.
    """
    # Load config
    bert_config = BertConfig.from_json_file(model_config.text_encoder.config)
    if encoder_width is not None:
        bert_config.encoder_width = encoder_width
    bert_config.gradient_checkpointing = checkpoint
    bert_config.fusion_layer = getattr(model_config.text_encoder, 'fusion_layer', bert_config.num_hidden_layers)

    # Resolve pretrained directory
    pretrained_dir = model_config.text_encoder.pretrained
    if not os.path.isdir(pretrained_dir):
        root = os.path.abspath(os.path.join(__file__, '..', '..', '..', '..'))
        candidate = os.path.join(root, 'weights', pretrained_dir)
        if os.path.isdir(candidate):
            pretrained_dir = candidate
        else:
            raise FileNotFoundError(f"Pretrained dir not found: {pretrained_dir} or {candidate}")

    print(f"Loading BERT from: {pretrained_dir}")
    print(f"Contents: {os.listdir(pretrained_dir)}")

    # Choose class and loading mode
    cls = BertForMaskedLM if pretrain else BertModel
    kwargs = dict(
        pretrained_model_name_or_path=pretrained_dir,
        config=bert_config,
        output_loading_info=pretrain,
        local_files_only=True
    )
    if not pretrain:
        kwargs['add_pooling_layer'] = False

    try:
        model, info = cls.from_pretrained(**kwargs)
    except Exception:
        kwargs['local_files_only'] = False
        model, info = cls.from_pretrained(**kwargs)

    return model



def build_bert_decoder(model_config, checkpoint, only_fusion_layer=True):
    """build text decoder the same as the multimodal encoder.

    Args:
        model_config (dict): model config.
        pretrain (bool): Whether to do pretrain or finetuning.
        checkpoint (bool): whether to do gradient_checkpointing.

    Returns: TODO

    """
    bert_config = BertConfig.from_json_file(model_config.text_encoder.config)
    bert_config.encoder_width = model_config.vision_encoder.d_model
    bert_config.gradient_checkpointing = checkpoint

    bert_config.fusion_layer = 0

    if only_fusion_layer:
        bert_config.num_hidden_layers = (
            bert_config.num_hidden_layers - model_config.text_encoder.fusion_layer
        )

    text_decoder, loading_info = BertLMHeadModel.from_pretrained(
        model_config.text_encoder.pretrained,
        config=bert_config,
        output_loading_info=True,
        local_files_only=True
    )

    return text_decoder

def build_lm_bert_decoder(model_config, checkpoint):
    """build text decoder the same as the multimodal encoder.

    Args:
        model_config (dict): model config.
        pretrain (bool): Whether to do pretrain or finetuning.
        checkpoint (bool): whether to do gradient_checkpointing.

    Returns: TODO

    """
    bert_config = BertConfig.from_json_file(model_config.text_encoder.config)
    bert_config.encoder_width = model_config.vision_encoder.d_model
    bert_config.gradient_checkpointing = checkpoint
    bert_config.fusion_layer = model_config.text_encoder.fusion_layer
    
    text_decoder, loading_info = BertLMHeadModel.from_pretrained(
        model_config.text_encoder.pretrained,
        config=bert_config,
        output_loading_info=True,
        local_files_only=True
    )

    return text_decoder
