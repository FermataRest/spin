//! Mutually-exclusive access to shared data.

use super::*;

#[doc(hidden)]
pub unsafe trait RawMutex {
    const INIT: Self;

    type Guard<'a>;

    fn try_lock(&self) -> Option<Self::Guard<'_>>;

    fn lock(&self) -> Self::Guard<'_>;

    unsafe fn unlock(guard: &mut Self::Guard<'_>);

    unsafe fn force_unlock(&self);

    fn is_locked(&self) -> bool {
        match self.try_lock() {
            // SAFETY: We just locked the mutex, so we have the exclusive right to unlock it
            Some(mut guard) => unsafe {
                Self::unlock(&mut guard);
                true
            },
            None => false,
        }
    }
}

/// A type providing mutually-exclusive access to shared data.
///
/// A mutex permits exactly one thread at a time to access its contents by forcing threads to call
/// [`Mutex::lock`]. The lifetime of the access is guarded by [`MutexGuard`], from which references
/// to the inner data may be obtained. When the guard is dropped, the access ends and the mutex may
/// be locked by another thread.
#[repr(C)] // repr(C) allows end users to enable (opt-into) cache related performance improvements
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
    /// Returns `true` if the mutex is currently locked.
    ///
    /// It should be noted that the return value of this function should be considered *out of date*
    /// the moment it is read: as such, it should not be used for synchronising or guarding
    /// anything. However, it can be useful as a heuristic to determine when a lock is under
    /// contention.
    pub fn is_locked(&self) -> bool {
        self.lock.is_locked()
    }

    /// Lock the mutex, allowing the current thread to access the data contained within.
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, T, L> {
        MutexGuard {
            guard: self.lock.lock(),
            // SAFETY: We've just locked the mutex so we now have exclusive access
            data: mem::ManuallyDrop::new(unsafe { &mut *self.data.get() }),
        }
    }

    /// Attempt to lock the mutex, returning `None` if it is currently locked.
    ///
    /// This function will never 'block' in the sense that it will never wait for another thread's
    /// critical section to finish before returning.
    #[inline]
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T, L>> {
        Some(MutexGuard {
            guard: self.lock.try_lock()?,
            // SAFETY: We've just locked the mutex so we now have exclusive access
            data: mem::ManuallyDrop::new(unsafe { &mut *self.data.get() }),
        })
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

impl<'a, T: ?Sized, L: RawMutex> MutexGuard<'a, T, L> {
    /// Decompose the guard into its fields without running the guard's `Drop` impl.
    fn decompose(mut self) -> (L::Guard<'a>, &'a mut T) {
        // SAFETY: We never touch the contents of `self.data` again
        let data = unsafe { mem::ManuallyDrop::take(&mut self.data) };
        let this = mem::ManuallyDrop::new(self);
        // SAFETY: We never expose a reference to `this` again, and never call its Drop impl, so we
        // are fine to assume ownership over its constituent parts.
        let guard = unsafe { core::ptr::read(&this.guard) };
        (guard, data)
    }

    /// Leak the mutex guard, permanently locking the mutex but allowing a reference to the mutex's
    /// data to live potentially as long as the mutex itself instead of just the guard.
    ///
    /// Note that [`Mutex::force_unlock`] may be used to return the mutex to an unlocked state
    /// afterward, but it is imperative that any references to the data are no longer live (in
    /// scope).
    pub fn leak(this: Self) -> &'a mut T {
        this.decompose().1
    }

    /// Map this mutex guard from the current inner data reference to a sub-reference of that same
    /// data.
    pub fn map<U, F: FnOnce(&mut T) -> &mut U>(this: Self, f: F) -> MutexGuard<'a, U, L> {
        let (guard, data) = this.decompose();
        MutexGuard {
            guard,
            data: mem::ManuallyDrop::new(f(data)),
        }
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
        // We use this instead of CAS loops to prevent cache bouncing at high contention
        //
        // CAS requires Exclusive access to the lock which can invalidate the cache on
        // the thread which has already acquired it. This Exclusive access is costly
        // since the CAS could fail.
        //
        // So, we do a pre-read and lock it if the lock wasnt already taken.
        // Pre-reads are cheap since they dont require an Exclusive
        loop
        {
            // Backoff
            //
            // Additionally, this enhances performance by requesting
            // RFOs
            while self
                .is_locked()
            {
                core::hint::spin_loop();
            }
            // Perform a pre-read. If the locks taken, Backoff
            //
            // If the lock isnt taken, we (try to) take the lock.
            // If `swap` and `load` agree on the lock state, we break the loop
            if
                !self
                    .is_locked() &&
                !self
                    .0
                    .swap(true, Ordering::Acquire)
            {
                // Return `self` once successfully locked
                return self;
            }
        }
    }

    #[inline]
    fn try_lock(&self) -> Option<Self::Guard<'_>> {
        // First we load the lock. If its locked, return `None`
        // If we get back false instead, we do a `swap`.
        //
        // Operation succeeds if both `load` and `swap` agree on 
        // the state of the lock.
        //
        // Suited for high contention.
        if self.is_locked() || self.0.swap(true, Ordering::Acquire) {
            None
        } else {
            Some(self)
        }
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

    #[inline]
    fn is_locked(&self) -> bool {
        self.0.load(Ordering::Relaxed)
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
    fn try_lock(&self) -> Option<Self::Guard<'_>> {
        // TODO: Replace with `fetch_update` to avoid manual CAS when upgrading MSRV
        let mut prev = self.queue.load(Ordering::SeqCst);
        loop {
            if self.serving.load(Ordering::Acquire) == prev {
                match self.queue.compare_exchange_weak(
                    prev,
                    prev.wrapping_add(1),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break Some(self),
                    Err(next_prev) => prev = next_prev,
                }
            } else {
                break None;
            }
        }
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

    #[inline]
    fn is_locked(&self) -> bool {
        self.queue.load(Ordering::Relaxed) != self.serving.load(Ordering::Relaxed)
    }
}
