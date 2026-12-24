"""Existing read-only official predicates for the isolated behavior suite.

Never installed in existing evaluation queues or exposed to the policy.
"""
from importlib import import_module


def module(name):
    package = (__package__ if __package__ == 'capability' or __package__.endswith('.capability')
               else 'versalscope.capability')
    return import_module(package+'.'+name)


def install():
    engine = module('engine')
    engine.PREDICATES.update({'is_A_xy_close_to_B_support_point',
                             'is_pointA_in_B_functional_bbox',
                             'is_A_point_above_B_point_by_z_range'})
