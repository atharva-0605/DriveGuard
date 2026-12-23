import { useQueryClient } from '@tanstack/react-query'
import * as React from 'react'

import { ApiError, registerUnauthorizedHandler, setInMemoryCsrfToken } from '@/api/client'
import { authApi } from '@/api/endpoints'
import type { UserAccountResponse } from '@/types/api'

interface AuthContextValue {
  user: UserAccountResponse | null
  isLoading: boolean
  isAuthenticated: boolean
  login: (email: string, password: string) => Promise<UserAccountResponse>
  register: (fullName: string, email: string, password: string) => Promise<void>
  logout: () => Promise<void>
  refreshUser: () => Promise<UserAccountResponse | null>
  clearLocalAuth: () => void
}

const AuthContext = React.createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient()
  const [user, setUser] = React.useState<UserAccountResponse | null>(null)
  const [isLoading, setIsLoading] = React.useState(true)

  const clearLocalAuth = React.useCallback(() => {
    setUser(null)
    setInMemoryCsrfToken(null)
    queryClient.clear()
  }, [queryClient])

  const refreshUser = React.useCallback(async () => {
    try {
      const account = await authApi.me()
      setUser(account)
      return account
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        setUser(null)
      }
      return null
    } finally {
      setIsLoading(false)
    }
  }, [])

  React.useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const account = await authApi.me()
        if (!cancelled) setUser(account)
      } catch (err) {
        if (!cancelled && err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          setUser(null)
        }
      } finally {
        if (!cancelled) setIsLoading(false)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  React.useEffect(() => {
    registerUnauthorizedHandler(() => {
      clearLocalAuth()
    })
    return () => registerUnauthorizedHandler(null)
  }, [clearLocalAuth])

  const login = React.useCallback(async (email: string, password: string) => {
    const res = await authApi.login({ email, password })
    setUser(res.user)
    return res.user
  }, [])

  const register = React.useCallback(async (fullName: string, email: string, password: string) => {
    await authApi.register({ full_name: fullName, email, password })
  }, [])

  const logout = React.useCallback(async () => {
    try {
      await authApi.logout()
    } finally {
      clearLocalAuth()
    }
  }, [clearLocalAuth])

  return (
    <AuthContext.Provider
      value={{
        user,
        isLoading,
        isAuthenticated: user !== null,
        login,
        register,
        logout,
        refreshUser,
        clearLocalAuth,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const ctx = React.useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
