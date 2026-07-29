//! Mutually-exclusive access to shared data.

use super::*;

unsafe trait RawMutex {
    const INIT: Self;
    type Guard<'a>;

    fn lock(&self) -> Self::Guard<'_>;
    unsafe fn unlock(guard: &mut Self::Guard<'_>);
    unsafe fn force_unlock(&self);
}

/// A type providing mutually-exclusive access to shared data.
///
/// A mutex permits exactly one thread at a time to access its contents by forcing threads to call
/// [`Mutex::lock`]. The lifetime of the access is guarded by [`MutexGuard`], from which references
/// to the inner data may be obtained. When the guard is dropped, the access ends and the mutex may
/// be locked by another thread.
pub struct Mutex<T: ?Sized, L = SpinMutex> {
    lock: L,
    data: UnsafeCell<T>,
}

unsafe impl<T: ?Sized + Send, L> Sync for Mutex<T, L> {}
unsafe impl<T: ?Sized + Send, L> Send for Mutex<T, L> {}

impl<T, L: RawMutex> Mutex<T, L> {
    /// Create a new mutex that wraps the given data.
    #[inline]
    pub const fn new(data: T) -> Self {
        Self {
            lock: L::INIT,
            data: UnsafeCell::new(data),
        }
    }

    /// Consumes the mutex, returning the inner data.
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }

    /// Get a mutable reference to the inner data.
    pub fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }
}

impl<T: ?Sized, L: RawMutex> Mutex<T, L> {
    /// Lock the mutex, allowing the current thread to access the data contained within.
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, T, L> {
        MutexGuard {
            guard: self.lock.lock(),
            // SAFETY: We've just locked the mutex so we now have exclusive access
            data: mem::ManuallyDrop::new(unsafe { &mut *self.data.get() }),
        }
    }

    /// Forcibly unlock the mutex, allowing any thread to lock it.
    ///
    /// This may be useful in situations where it is not possible to pass a [`MutexGuard`] around to
    /// represent the lifetime of the critical section, such as over an FFI boundary.
    ///
    /// # Safety
    ///
    /// - The mutex must already be locked.
    /// - The [`MutexGuard`] obtained when previously locking must have been leaked. See
    ///   [`MutexGuard::leak`].
    #[inline]
    pub unsafe fn force_unlock(&self) {
        // SAFETY: Caller promises that this is OK
        self.lock.force_unlock();
    }
}

/// A guard type that represents the lifetime of a [`Mutex`]'s critical section.
///
/// The guard provides convenient access to the data it guards via its [`Deref`] and [`DerefMut`]
/// implementations.
pub struct MutexGuard<'a, T: ?Sized, L: RawMutex> {
    guard: L::Guard<'a>,
    // `ManuallyDrop` is used here to prevent the compiler considering the reference as live. If it
    // considered it as live, the `Drop` impl would have no option but to unlock the mutex before
    // the reference's liveness period ends
    // TODO: Replace with `MaybeDangling` when stable
    data: mem::ManuallyDrop<&'a mut T>,
}

impl<'a, T: ?Sized, L: RawMutex> Deref for MutexGuard<'a, T, L> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &*self.data
    }
}
impl<'a, T: ?Sized, L: RawMutex> DerefMut for MutexGuard<'a, T, L> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut *self.data
    }
}

impl<'a, T: ?Sized, L: RawMutex> Drop for MutexGuard<'a, T, L> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: We never deref `self.data` again
        unsafe { L::unlock(&mut self.guard) }
    }
}

/// A locking strategy for [`Mutex`] implemented via a naive CAS on an atomic boolean.
pub struct SpinMutex(AtomicBool);

// SAFETY: `SpinMutex` properly implements a critical section
unsafe impl RawMutex for SpinMutex {
    const INIT: Self = Self(AtomicBool::new(false));

    type Guard<'a> = &'a Self;

    #[inline]
    fn lock(&self) -> Self::Guard<'_> {
        while self
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        self
    }

    #[inline]
    unsafe fn unlock(this: &mut Self::Guard<'_>) {
        // SAFETY: Caller is required to ensure that this call is paired with a previous call to `Self::lock`
        this.force_unlock();
    }

    #[inline]
    unsafe fn force_unlock(&self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A fair locking strategy for [`Mutex`] implemented via a naive CAS in which threads get access to
/// the lock according to the order in which they call [`Mutex::lock`].
pub struct TicketMutex {
    serving: AtomicUsize,
    queue: AtomicUsize,
}

// SAFETY: `SpinMutex` properly implements a critical section
unsafe impl RawMutex for TicketMutex {
    const INIT: Self = Self {
        serving: AtomicUsize::new(0),
        queue: AtomicUsize::new(0),
    };

    type Guard<'a> = &'a Self;

    #[inline]
    fn lock(&self) -> Self::Guard<'_> {
        let ticket = self.queue.fetch_add(1, Ordering::Relaxed);
        // Note: technically, this is unsound due to overflow if there are >= `usize::MAX` threads
        // and they are scheduled such that the first to acquire isn't scheduled until the last to
        // acquire performs it acquire. Good luck hitting that case though.

        while self.serving.load(Ordering::Acquire) != ticket {
            core::hint::spin_loop();
        }
        self
    }

    #[inline]
    unsafe fn unlock(this: &mut Self::Guard<'_>) {
        // SAFETY: Caller is required to ensure that this call is paired with a previous call to `Self::lock`
        this.force_unlock();
    }

    #[inline]
    unsafe fn force_unlock(&self) {
        self.serving.fetch_add(1, Ordering::Release);
    }
}
