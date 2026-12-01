import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';

import { getMe, login as loginCall, logout as logoutCall } from '../api/client';
import type { Me } from '../api/client';
import { ApiError } from '../api/errors';
import { runtime } from '../api/request';
import { isPublicPath } from '../routes';
import { loginPath } from './session';

type Status = 'loading' | 'anonymous' | 'authenticated' | 'error';

interface AuthState {
  status: Status;
  me: Me | undefined;
  signIn: (email: string, password: string) => Promise<Me>;
  signOut: () => Promise<void>;
  /** Reads the caller again: after a flow that signs in without the login form (onboarding). */
  refresh: () => Promise<Me>;
}

const AuthContext = createContext<AuthState | undefined>(undefined);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status>('loading');
  const [me, setMe] = useState<Me | undefined>(undefined);
  const navigate = useNavigate();
  const location = useLocation();
  const here = `${location.pathname}${location.search}`;

  useEffect(() => {
    runtime.onUnauthorized = () => {
      setMe(undefined);
      setStatus('anonymous');
      if (location.pathname !== '/login' && !isPublicPath(location.pathname)) {
        navigate(loginPath(here), { replace: true });
      }
    };
    return () => {
      runtime.onUnauthorized = undefined;
    };
  }, [navigate, location.pathname, here]);

  useEffect(() => {
    let live = true;
    getMe()
      .then(({ data }) => {
        if (!live) return;
        setMe(data);
        setStatus('authenticated');
      })
      .catch((error: unknown) => {
        if (!live) return;
        setStatus(error instanceof ApiError && error.status === 401 ? 'anonymous' : 'error');
      });
    return () => {
      live = false;
    };
  }, []);

  const signIn = useCallback(async (email: string, password: string) => {
    await loginCall(email, password);
    const { data } = await getMe();
    setMe(data);
    setStatus('authenticated');
    return data;
  }, []);

  const refresh = useCallback(async () => {
    const { data } = await getMe();
    setMe(data);
    setStatus('authenticated');
    return data;
  }, []);

  const signOut = useCallback(async () => {
    await logoutCall();
    setMe(undefined);
    setStatus('anonymous');
  }, []);

  const value = useMemo(
    () => ({ status, me, signIn, signOut, refresh }),
    [status, me, signIn, signOut, refresh],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const state = useContext(AuthContext);
  if (state === undefined) throw new Error('useAuth needs an AuthProvider');
  return state;
}

/** The caller and what it may do. The server decides every request; the console only hides what
 * it already knows would be refused. Permissions and features it was not told are denied. */
export function useMe(): {
  me: Me | undefined;
  can: (permission: string) => boolean;
  licensed: (feature: string) => boolean;
} {
  const { me } = useAuth();
  return useMemo(
    () => ({
      me,
      can: (permission: string) => me?.permissions?.includes(permission) ?? false,
      licensed: (feature: string) => me?.features?.[feature] === true,
    }),
    [me],
  );
}
