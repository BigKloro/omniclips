import React, { useEffect, useId, useRef } from 'react';

export default function ModalDialog({
  open,
  onClose,
  labelledBy,
  cardClassName = 'modal-card stack-md',
  children,
}) {
  const dialogRef = useRef(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) {
        if (typeof dialog.showModal === 'function') {
          dialog.showModal();
        } else {
          dialog.setAttribute('open', '');
        }
      }
    } else if (dialog.open) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [open]);

  if (!open) return null;

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={labelledBy}
      onCancel={(e) => {
        e.preventDefault();
        onClose?.();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose?.();
      }}
    >
      <div className={cardClassName}>{children}</div>
    </dialog>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  busy = false,
  danger = true,
  onCancel,
  onConfirm,
}) {
  const titleId = useId();

  return (
    <ModalDialog open={open} onClose={busy ? undefined : onCancel} labelledBy={titleId}>
      <div className="stack-xs">
        <h2 id={titleId} className="section-heading">
          {title}
        </h2>
        <p className="small muted" style={{ margin: 0 }}>
          {message}
        </p>
      </div>
      <div className="row-end">
        <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={onCancel}>
          {cancelLabel}
        </button>
        <button
          type="button"
          className={`btn btn-sm ${danger ? 'btn-danger' : 'btn-primary'}`}
          disabled={busy}
          onClick={onConfirm}
        >
          {busy ? 'Working...' : confirmLabel}
        </button>
      </div>
    </ModalDialog>
  );
}
