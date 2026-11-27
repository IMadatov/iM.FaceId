/**
 * Reads an image file as a FileReader data URL. The result (including the
 * `data:image/...;base64,` prefix) is sent to the server unchanged — the
 * API accepts the full data URL. The file never touches storage or logs.
 *
 * Shared by the faces and matching panels, which previously each held a
 * byte-identical private copy. Extracted on one specific ground rather
 * than on general DRY grounds: the server is strict about data-URL
 * fidelity (it accepts the prefixed form as-is and rejects a mangled one
 * with a decode error that points nowhere near the cause), so two copies
 * free to diverge on exactly that detail is the wrong shape. One
 * definition, one behaviour, both call sites.
 *
 * Deliberately does not strip the prefix, does not re-encode, and does not
 * inspect the bytes: the file content is biometric PII and this function is
 * the only thing standing between the picker and the request body.
 */
export function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}
