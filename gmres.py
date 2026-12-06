#!bin/usr/python3
# coding=utf-8

import numpy as np
from scipy.linalg import lu, solve, ldl, cholesky, lstsq
from scipy.sparse.linalg import splu, spsolve
import math
import logging
import sys
import argparse
import pdb

class gmres ():

    @staticmethod
    def __check_shape(x, dim=None, varname=""):
        """! Static methot for checking the shape of the matrixes and vectors

        @param x the np.array that need to be checked
        @param dim the dimension that the vector should have, defaults to "None"
        @param varname the name of the variable, defaults to ""

        @return x if the dim is right
        """
        if isinstance(x, np.ndarray):
            if dim == None or x.shape == dim:
                return x
            else:
                raise TypeError(f'<{varname}> has shape <{x.shape}> expected <{dim}>')
        else:
            raise TypeError(f'<{varname}> is not {type({np.ndarray})}')

    def __init__(self, A, b, tol=1e-8, verbose=False):
        """! The GMRES initializer

        @param A matrix R(m,n)
        @param b vector R(m)
        @param tol maximum tolerance for operations, defaults to 1e-8
        @param verbose if we want to log to the stdout too or not, default to False
        """

        self.logger = logging.getLogger('execution_logger')
        self.logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler ("execution.log", mode='w')
        fh.setLevel(logging.DEBUG)
        self.logger.addHandler(fh)

        if verbose:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(logging.DEBUG)
            self.logger.addHandler(handler)
        self.logger.info('Class created with success and started the logger')
        self.tol = tol

        # shape of A is assumed to be correct
        self.A = self.__check_shape(A, varname="A")
        m, n = A.shape
        self.a_size = n

        self.b = self.__check_shape(b, dim=(m,), varname="b")

    def execute(self, k = np.inf):
        """! The function that execute the algorithm

        @param k the maximum k iterations. Default is np.inf, so it stops only at convergence.
        """

        q = self.b / np.linalg.norm(self.b) #the q0 starting vector.
        H = np.zeros ( shape=(self.n, self.n) ) #dovremmo non fare così

        for j in range (k):

            w = self.A * q

            H_j = np.zeros(j+1) # creiamo una colonna di lunghezza j+1

            for i in range (j):
                H_j[i] = q.T * w
                w = w - H_j[i] * q

            H_j[j] = np.linalg.norm(w)

            q = w / H_j[j]

            if j == 1:
                H = H_j;
            else:
                H = np.concatenate(H, np.zeroes(j), axis=1) #aggiungiamo vari zero sotto.
                H = np.concatenate(H, H_j) #appendiamo

            self.logger.info(f"H:\n{H}")

            #fine arnoldi.

            y = lstsq(H, np.linalg.norm(self.b)[:j] * np.eye(j, 1)) # da cambiare con qr decomposition

            


g = gmres()