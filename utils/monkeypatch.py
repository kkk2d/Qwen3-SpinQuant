# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# This code is based on QuaRot(https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

import copy
import functools
import importlib
import types


def copy_func_with_new_globals(f, globals=None):
    """Based on https://stackoverflow.com/a/13503277/2988730 (@unutbu)"""
    if globals is None:
        globals = f.__globals__
    g = types.FunctionType(
        f.__code__,
        globals,
        name=f.__name__,
        argdefs=f.__defaults__,
        closure=f.__closure__,
    )
    g = functools.update_wrapper(g, f)
    g.__module__ = f.__module__
    g.__kwdefaults__ = copy.copy(f.__kwdefaults__)
    return g
def _get_original_method(
  module,
  method_name,
):
  method = getattr(
    module,
    method_name,
  )

  original_method = getattr(
    method,
    "__func__",
    method,
  )

  if not isinstance(
    original_method,
    types.FunctionType,
  ):
    raise TypeError(
      f"{module.__class__.__name__}.{method_name}"
    )
    
  return original_method

def _resolve_function(
  original_method,
  method_globals,
  function_name,
):
  target_function = method_globals.get(
    function_name,
  )
  if target_function is not None:
    return target_function


  module_name = getattr(
    original_method,
    "__module__",
    None,
  )
  if module_name is not None:
    try:
      method_module = importlib.import_module(
        module_name,
      )
    except Exception as exc:
      raise ImportError(
        f"Failed to import the module "
        f"{module_name!r} while resolving "
        f"function {function_name!r}."
      ) from exc

    target_function = getattr(
      method_module,
      function_name,
      None,
    )
    if target_function is not None:
      return target_function

  related_names = sorted(
    name
    for name in method_globals
    if (
      "rotary" in name.lower()
      or "attention" in name.lower()
    )
  )
  raise KeyError(
    f"Cannot find function {function_name!r} "
    f"for method "
    f"{original_method.__module__}."
    f"{original_method.__qualname__}. "
    f"Related names in method globals: "
    f"{related_names}"
  )

def add_wrapper_after_function_call_in_method(
    module,
    method_name,
    function_name,
    wrapper_fn,
):
    """
    This function adds a wrapper after the output of a function call in the method named `method_name`.
    Only calls directly in the method are affected. Calls by other functions called in the method are not affected.
    """

    # original_method = getattr(module, method_name).__func__
    original_method = _get_original_method(
      module,
      method_name,
    )
    method_globals = dict(original_method.__globals__)
    target_function = _resolve_function(
      original_method,
      method_globals,
      function_name,
    )
    wrapper = wrapper_fn(target_function,)
    method_globals[function_name] = wrapper
    new_method = copy_func_with_new_globals(original_method, globals=method_globals)
    bound_method = new_method.__get__(
      module,
      module.__class__,
    )
    setattr(module, method_name, bound_method,)
    return wrapper
