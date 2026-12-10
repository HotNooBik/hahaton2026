export interface ParamInputHandle {
  focus: () => void;
  startTyping: (char: string) => void;
}

const handles = new Map<string, ParamInputHandle>();

export function registerParamInput(key: string, handle: ParamInputHandle): () => void {
  handles.set(key, handle);
  return () => {
    if (handles.get(key) === handle) {
      handles.delete(key);
    }
  };
}

export function focusAndSeedParamInput(
  paramName: string,
  char: string,
  preferredKey?: string,
): boolean {
  if (preferredKey) {
    const preferred = handles.get(preferredKey);
    if (preferred) {
      preferred.focus();
      preferred.startTyping(char);
      return true;
    }
  }
  const panelHandle = handles.get(`panel:${paramName}`);
  if (panelHandle) {
    panelHandle.focus();
    panelHandle.startTyping(char);
    return true;
  }
  return false;
}
