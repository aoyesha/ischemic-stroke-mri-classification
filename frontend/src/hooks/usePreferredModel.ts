import { useCallback, useEffect, useState } from 'react'
import type { ModelName } from '../lib/api'

export const MODEL_STORAGE_KEY = 'ischemic-ai-model'
export const MODEL_CHANGED_EVENT = 'ischemicai:model-changed'

function storedModel(): ModelName {
  return window.localStorage.getItem(MODEL_STORAGE_KEY) === 'baseline' ? 'baseline' : 'attention'
}

export function usePreferredModel() {
  const [model, setModelState] = useState<ModelName>(storedModel)

  const setModel = useCallback((nextModel: ModelName) => {
    const changed = storedModel() !== nextModel
    window.localStorage.setItem(MODEL_STORAGE_KEY, nextModel)
    setModelState(nextModel)
    if (changed) window.dispatchEvent(new CustomEvent<ModelName>(MODEL_CHANGED_EVENT, { detail: nextModel }))
  }, [])

  useEffect(() => {
    const syncModel = (event: StorageEvent) => {
      if (event.key === MODEL_STORAGE_KEY) setModelState(storedModel())
    }
    window.addEventListener('storage', syncModel)
    return () => window.removeEventListener('storage', syncModel)
  }, [])

  return [model, setModel] as const
}
