from typing import List
from utils import DotDict
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, hparams: DotDict, is_multimodal: bool = False):
        super(LSTM, self).__init__()
        self.hparams = hparams
        self.is_multimodal = is_multimodal
        self.n_layers = self.hparams.n_layers
        self.input_dim = self.hparams.enc_in
        self.hidden_dim = self.hparams.hidden_dim
        self.hidden_feat_dim = self.hidden_dim
        self.batch_first = self.hparams.batch_first
        self.drop_rate = self.hparams.drop_rate
        self.pred_len = self.hparams.pred_len
        self.seq_len = self.hparams.seq_len

        self.encoder = nn.LSTM(
            self.input_dim,
            self.hidden_dim,
            num_layers=self.n_layers,
            batch_first=self.batch_first,
            dropout=self.drop_rate,
        )
        self.decoder = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=1,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.head = nn.Linear(self.seq_len, self.pred_len)
        # # initialize weights
        # for model in self.modules():
        #     if type(model) in [nn.Linear]:
        #         nn.init.xavier_uniform_(model.weight)
        #         nn.init.zeros_(model.bias)
        #     elif type(model) in [nn.LSTM, nn.RNN, nn.GRU]:
        #         nn.init.orthogonal_(model.weight_hh_l0)
        #         nn.init.xavier_uniform_(model.weight_ih_l0)
        #         nn.init.zeros_(model.bias_hh_l0)
        #         nn.init.zeros_(model.bias_ih_l0)

    def forward(self, x: torch.tensor, seq_lengths: List[int] = None):
        if seq_lengths is not None:
            x = torch.nn.utils.rnn.pack_padded_sequence(
                x,
                seq_lengths,
                batch_first=True,
                enforce_sorted=False,
                # input (Tensor): padded batch of variable length sequences.
                # lengths (Tensor or list(int)): list of sequence lengths of each batch
                #     element (must be on the CPU if provided as a tensor).
            )
            """batch 내 instance 별 시계열 길이가 동일해야 하므로 padding으로 맞추는 함수
                약간 직관적이지 않게 batch를 하나의 sequence로 합치더라...
                
                RNN 모델에 padding 까지만 학습 할 수 있도록 PackedSequence 객체를 생성. 
                Step 1. pack_padded_sequence에 (input tensor, lengths), 
                    옵션으로 batch_first를 넣어서 PackedSequence개체를 모델에 주입.
                Step 2. pad_packed_sequence 에는 PackedSequence 객체가 파라미터로 들어가며, 
                    PackedSequence를 다시 원래 Tensor로 복구.
                >>> input_batch = pack_padded_sequence(embeded, lengths.tolist(), batch_first=True)
                >>> input_batch, hidden = self.lstm(input_batch)
                >>> output, output_length = pad_packed_sequence(input_batch, batch_first=True)
                >>> output = output[range(output.shape[0]), lengths - 1, :]  # index slicing으로 값 추출
            """

        # feedforward lstm
        # output, (hidden_state, cell_state) = self.model(x)
        # shape : num_layer x len_timePoint x num_hidden_features
        out_encoder, h_encoder = self.encoder(x)

        out_decoder, h_decoder = self.decoder(out_encoder)
        out_head = self.head(out_decoder.squeeze())

        return out_head.unsqueeze(2)

        # pad_packed_sequence 구현
        # 그러나, feature 추출용으로 쓰니깐 sequence 길이 복원 안함
        # output, output_length = torch.nn.utils.rnn.pad_packed_sequence(
        #     x, batch_first=True
        # )

        # iterative test하는 코드 예시
        # def predict_future(eval_model, data_source,steps):
        #     eval_model.eval()
        #     _ , data = get_batch(data_source, 0,1)
        #     with torch.no_grad():
        #         for i in range(0, steps,1):
        #             input = torch.clone(data[-input_window:])
        #             input[-output_window:] = 0
        #             output = eval_model(data[-input_window:])
        #             data = torch.cat((data, output[-1:]))

        #     data = data.cpu().view(-1)
