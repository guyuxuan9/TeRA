# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from typing import Optional, List
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from peft_local.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft_local.utils.other import transpose

from .._buffer_dict import BufferDict


class TeraLayer(BaseTunerLayer):
    # List all names of layers that may contain adapter weights
    adapter_layer_names = ("Tera_lambda_in", "Tera_lambda_out")
    other_param_names = ("Tera_in", "Tera_out", "Tera_core")

    def __init__(self, base_layer: nn.Module, **kwargs):
        self.base_layer = base_layer
        self.Tera_dropout = nn.ModuleDict({})

        # For storing vector scale
        self.Tera_lambda_in = nn.ParameterDict({})
        self.Tera_lambda_out = nn.ParameterDict({})

        # Stores a reference to the tera_A/B BufferDict.
        # Set to `None` otherwise to avoid computation with random weights
        self.Tera_in: Optional[BufferDict] = None # shape: [num_factors_in, factor_in_dim, factor_in_dim]
        self.Tera_out: Optional[BufferDict] = None # shape: [num_factors_out, factor_out_dim, factor_out_dim]
        self.Tera_core: Optional[BufferDict] = None # stored as a matrix of shape (in_feature, out_feature). To be folded to a tensor in get_delta_weight().

        # Mark the weight as unmerged
        self._disable_adapters = False
        self.merged_adapters = []

        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            in_features, out_features = base_layer.in_features, base_layer.out_features
        elif isinstance(base_layer, Conv1D):
            in_features, out_features = (
                base_layer.weight.ds_shape if hasattr(base_layer.weight, "ds_shape") else base_layer.weight.shape
            )

        self.in_features = in_features
        self.out_features = out_features
        self.kwargs = kwargs

    @property
    def merged(self) -> bool:
        return bool(self.merged_adapters)

    def update_layer(
        self,
        adapter_name,
        Tera_in: BufferDict,
        Tera_out: BufferDict,
        Tera_core: BufferDict,
        Tera_dropout,
        init_weights,
        d_initial: float = 0.1,
        factor_dim_in: int = 8,
        factor_dim_out: int = 8
    ):
        # if r_D <= 0:
        #     raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        # self.r_D[adapter_name] = r_D

        if Tera_dropout > 0.0:
            Tera_dropout_layer = nn.Dropout(p=Tera_dropout)
        else:
            Tera_dropout_layer = nn.Identity()

        self.Tera_dropout.update(nn.ModuleDict({adapter_name: Tera_dropout_layer}))
        # Actual trainable parameters
        self.factor_dim_in = factor_dim_in
        self.factor_dim_out = factor_dim_out
        
        self.num_factors_in = int(math.log(self.in_features, self.factor_dim_in)) if self.factor_dim_in != -1 else 1
        self.num_factors_out = int(math.log(self.out_features, self.factor_dim_out)) if self.factor_dim_out != -1 else 1

        if self.factor_dim_in != -1:
            self.Tera_lambda_in[adapter_name] = nn.ParameterList([nn.Parameter(torch.randn(self.factor_dim_in), requires_grad=True) for _ in range(self.num_factors_in)])
        else:
            self.Tera_lambda_in[adapter_name] = nn.ParameterList([nn.Parameter(torch.randn(self.in_features), requires_grad=True)])

        if self.factor_dim_out == -1:
            self.Tera_lambda_out[adapter_name] = nn.ParameterList([nn.Parameter(torch.randn(self.out_features), requires_grad=True)])
        else:
            self.Tera_lambda_out[adapter_name] = nn.ParameterList([nn.Parameter(torch.randn(self.factor_dim_out), requires_grad=True) for _ in range(self.num_factors_out)])
        
        self.has_remaining_factor = (self.factor_dim_out ** self.num_factors_out != self.out_features) if (self.factor_dim_out != -1) else False
        if self.has_remaining_factor:
            self.remaining_factor = self.out_features // (self.factor_dim_out ** self.num_factors_out)
            remaining_lambda_out = nn.Parameter(torch.randn(self.remaining_factor), requires_grad=True)
            self.Tera_lambda_out[adapter_name].append(remaining_lambda_out)

        # non trainable references to vera_A/B buffers
        self.Tera_in = Tera_in
        self.Tera_out = Tera_out
        self.Tera_core = Tera_core
        if adapter_name not in Tera_in:
            # This means that this is not the first VeRA adapter. We have to add an entry in the dict for this adapter.
            if len(self.Tera_in) < 1:
                raise ValueError(
                    "The `Tera_in`, `Tera_out`, and `Tera_d` buffers are empty. This should not happen. Please report this issue."
                )
            # we can take any of the existing adapter's parameters, as they should all be identical
            Tera_in_param = list(self.Tera_in.values())[0]
            Tera_out_param = list(self.Tera_out.values())[0]
            Tera_core_param = list(self.Tera_core.values())[0]

            self.Tera_in[adapter_name] = Tera_in_param
            self.Tera_out[adapter_name] = Tera_out_param
            self.Tera_core[adapter_name] = Tera_core_param

        if init_weights:
            self.reset_Tera_parameters(adapter_name, d_initial=d_initial)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters)

    def reset_Tera_parameters(self, adapter_name, d_initial: float = 0.1):
        if adapter_name in self.Tera_lambda_in.keys():
            with torch.no_grad():
                # in_feature modes
                # nn.init.zeros_(self.Tera_lambda_in[adapter_name][0])
                # for i in range(1, len(self.Tera_lambda_in[adapter_name])):
                #     nn.init.zeros_(self.Tera_lambda_in[adapter_name][i]).fill_(d_initial)
                #     nn.init.zeros_(self.Tuckervera_v3_lambda_in[adapter_name][i]).fill_(d_initial)
                # # out_feature modes
                # for i in range(len(self.Tera_lambda_out[adapter_name])):
                #     nn.init.zeros_(self.Tera_lambda_out[adapter_name][i]).fill_(d_initial)

                for i in range(len(self.Tera_lambda_in[adapter_name])):
                    nn.init.zeros_(self.Tera_lambda_in[adapter_name][i]).fill_(d_initial)

                for i in range(len(self.Tera_lambda_out[adapter_name])):
                    nn.init.zeros_(self.Tera_lambda_out[adapter_name][i]).fill_(d_initial)

                if self.factor_dim_out == -1:
                    nn.init.zeros_(self.Tera_lambda_out[adapter_name][0])
                else:
                    nn.init.zeros_(self.Tera_lambda_in[adapter_name][0])

class Linear(nn.Linear, TeraLayer):
    # Vera implemented in a dense layer
    def __init__(
        self,
        base_layer,
        Tera_in: BufferDict,
        Tera_out: BufferDict,
        Tera_core: BufferDict,
        adapter_name: str,
        Tera_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        init_weights: bool = True,
        d_initial: float = 0.1,
        factor_dim_in: int = 8,
        factor_dim_out: int = 8,
        **kwargs,
    ) -> None:
        # this gets the init from nn.Linear's super perspective, i.e. nn.Module.__init__, which should always be called
        super(nn.Linear, self).__init__()
        TeraLayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out

        self._active_adapter = adapter_name
        self.update_layer(adapter_name, Tera_in, Tera_out, Tera_core, Tera_dropout, init_weights, d_initial=d_initial, factor_dim_in=factor_dim_in, factor_dim_out=factor_dim_out)
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`List[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        for active_adapter in adapter_names:
            if active_adapter in self.Tera_lambda_in.keys():
                base_layer = self.get_base_layer()
                if safe_merge:
                    # Note that safe_merge will be slower than the normal merge
                    # because of the copy operation.
                    orig_weights = base_layer.weight.data.clone()

                    orig_weights += self.get_delta_weight(active_adapter)

                    if not torch.isfinite(orig_weights).all():
                        raise ValueError(
                            f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                        )

                    base_layer.weight.data = orig_weights
                else:
                    base_layer.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return

        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.Tera_lambda_in.keys():
                self.get_base_layer().weight.data -= self.get_delta_weight(active_adapter)

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        Compute the delta weight for the given adapter.

        Args:
            adapter (str):
                The name of the adapter for which the delta weight should be computed.
        """
        Tera_in = self.Tera_in[adapter] # shape: [total_num_factors_in, factor_in_dim, factor_in_dim]
        Tera_out = self.Tera_out[adapter] # shape: [total_num_factors_out, factor_out_dim, factor_out_dim]
        Tera_core = self.Tera_core[adapter] # shape: [total_in_feature, total_out_feature]

        device = Tera_in.device
        dtype = Tera_in.dtype

        # In case users wants to merge the adapter weights that are in
        # (b)float16 while being on CPU, we need to cast the weights to float32, perform the merge and then cast back to
        # (b)float16 because some CPUs have slow bf16/fp16 matmuls.
        cast_to_fp32 = device.type == "cpu" and (dtype == torch.float16 or dtype == torch.bfloat16)

        Tera_lambda_in = self.Tera_lambda_in[adapter]
        Tera_lambda_out = self.Tera_lambda_out[adapter]

        if self.has_remaining_factor:
            new_shape = [self.factor_dim_in] * self.num_factors_in + [self.factor_dim_out] * self.num_factors_out + [self.remaining_factor]
        elif self.factor_dim_out == -1:
            new_shape = [self.factor_dim_in] * self.num_factors_in + [self.out_features]
        elif self.factor_dim_in == -1:
            new_shape = [self.in_features] + [self.factor_dim_out] * self.num_factors_out
        else:
            new_shape = [self.factor_dim_in] * self.num_factors_in + [self.factor_dim_out] * self.num_factors_out

        if cast_to_fp32:
            Tera_in = Tera_in.float()
            Tera_out = Tera_out.float()
            Tera_core = Tera_core.float()
            Tera_lambda_in = [x.float() for x in Tera_lambda_in]
            Tera_lambda_out = [x.float() for x in Tera_lambda_out]
        
        # As adapted layers may have different shapes and VeRA contains a single shared pair of A and B matrices,
        # we initialize these matrices with the largest required size for each dimension.
        # During the forward pass, required submatrices are sliced out from the shared vera_A and vera_B.

        sliced_in = (
            Tera_in[:self.num_factors_in, :, :].to(device) 
            if self.factor_dim_in != -1 
            else Tera_in[:self.in_features, :self.in_features].to(device)
        )

        sliced_out = (
            Tera_out[:self.num_factors_out, :, :].to(device) 
            if self.factor_dim_out != -1 
            else Tera_out[:self.out_features, :self.out_features].to(device)
        )

        if self.has_remaining_factor:
            sliced_remaining = Tera_out[self.num_factors_out, :self.remaining_factor, :self.remaining_factor].to(device) # shape: [remaining_factor, remaining_factor]
        sliced_core = Tera_core[:self.in_features, :self.out_features].reshape(*new_shape).to(device) # shape: [in_feature, out_feature]
        

        if self.factor_dim_in == -1:
            Tera_lambda_in = Tera_lambda_in[0].unsqueeze(-1) # shape [in_features, 1]
        else:
            Tera_lambda_in = torch.stack([x.unsqueeze(-1) for x in Tera_lambda_in]) # shape [num_factors_in, factor_dim_in, 1]

        if self.factor_dim_out == -1:
            Tera_lambda_out = Tera_lambda_out[0].unsqueeze(-1) # shape [out_features, 1]
        elif self.has_remaining_factor:
            Tera_lambda_out_remaining = Tera_lambda_out[-1].unsqueeze(-1) # shape [remaining_factor, 1]
            Tera_lambda_out = torch.stack([x.unsqueeze(-1) for x in Tera_lambda_out[:-1]])  # shape [num_factors_out, factor_dim_out, 1]
        else:
            Tera_lambda_out = torch.stack([x.unsqueeze(-1) for x in Tera_lambda_out])  # shape [num_factors_out, factor_dim_out, 1]
        
        # self.factor_dim_out == -1, shape=[out_features, out_features]; otherwise, shape=[num_factors_out, factor_out_dim, factor_out_dim]
        scaled_out = sliced_out * Tera_lambda_out
        # self.factor_dim_in == -1, shape=[in_features, in_features]; otherwise, shape=[num_factors_in, factor_in_dim, factor_in_dim]
        scaled_in = sliced_in * Tera_lambda_in

        out = sliced_core # shape: (factor_in_dim, factor_in_dim, ...,  factor_out_dim, factor_out_dim, ...) or (factor_in_dim, factor_in_dim, ..., out_features)
        if self.factor_dim_in == -1:
            shape_prev = out.shape
            out = out.reshape(self.in_features, -1)
            out = scaled_in @ out
            out = out.reshape(shape_prev)
        else:
            for mode, mat in enumerate(scaled_in):
                out = torch.tensordot(out, mat, dims=([mode], [0]))
                out = out.moveaxis(-1, mode)
        
        if self.factor_dim_out == -1:
            out = out.reshape(self.out_features, self.in_features)
            out = scaled_out @ out
        else:
            for mode, mat in enumerate(scaled_out):
                out = torch.tensordot(out, mat, dims=([self.num_factors_in + mode], [0]))
                out = out.moveaxis(-1, (self.num_factors_in + mode))
        
        if self.has_remaining_factor:
            out = torch.tensordot(out, sliced_remaining*Tera_lambda_out_remaining, dims=([-1], [0]))

        output_tensor = transpose(out.reshape(self.out_features, self.in_features), self.fan_in_fan_out)

        if cast_to_fp32:
            output_tensor = output_tensor.to(dtype=dtype)

        return output_tensor

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.Tera_lambda_in.keys():
                    continue

                dropout = self.Tera_dropout[active_adapter]
                x = x.to(self.Tera_lambda_in[active_adapter][0].dtype)
                delta_weight = self.get_delta_weight(active_adapter)

                result = result + F.linear(dropout(x), delta_weight)

        result = result.to(previous_dtype)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "tera." + rep
