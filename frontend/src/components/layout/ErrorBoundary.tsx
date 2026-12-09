import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
  fallbackTitle?: string;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('UI render error:', error, info);
  }

  private handleReset = (): void => {
    this.setState({ error: null });
  };

  render(): ReactNode {
    const { error } = this.state;
    if (error) {
      return (
        <div className="alert-error" role="alert">
          <div style={{ fontWeight: 650, marginBottom: 4 }}>
            {this.props.fallbackTitle ?? 'Не удалось отобразить компонент'}
          </div>
          <div className="mono" style={{ fontSize: 12, marginBottom: 8 }}>
            {error.message}
          </div>
          <button type="button" className="btn btn-sm" onClick={this.handleReset}>
            Повторить попытку
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
